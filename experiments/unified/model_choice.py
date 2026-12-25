"""Exact cal screening for two tiers on a common prefix. See MODEL_PROTOCOL.md.

Read all four S0 columns only in the authorized calibration split. For test,
construct only the locked requests using public inputs, freeze all outputs,
then score reference and external labels. Does not modify steps A or C.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from heapq import heappush, heapreplace
from itertools import combinations, permutations
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from system.execution.queues import Lane, Packed
from system.physical.menu import compile_query, ns

from .common import compressed, digest, read, records, save
from .data import catalog, labels, load, sha, verify_inputs
from .metrics import returns, score
from .protocol import PRICING, SEEDS, SURFACES, TIERS
from .public import menu_digest, public
from .results import check_evaluation, write_csv
from .surfaces import code as surface_code
from .surfaces import dispatch

RULES = ("single", "parity", "lex", "price")
ORDERS = ("lexical", "random")
TI = tuple(range(len(TIERS)))
PAIRS = tuple("".join(map(str, p)) for p in combinations(TI, 2))


def cumsum(values):
    return np.r_[np.int64(0), np.cumsum(values, dtype=np.int64)]


def split(menu, ids, rule):
    if rule == "single":
        return np.zeros(len(ids), bool)
    if rule == "parity":
        return np.arange(len(ids)) % 2 == 1
    if rule == "lex":
        signal = menu.lexical
    elif rule == "price":
        signal = menu.costs[0][:, 31]
    else:
        raise ValueError("unknown split")
    return signal[ids] > np.median(signal)


@dataclass
class Queue:
    ids: np.ndarray
    flag: np.ndarray
    counts: tuple
    lanes: dict

    @classmethod
    def build(cls, menu, seed, order, rule, tiers):
        ids = menu.order(seed, order)
        flag = split(menu, ids, rule)
        counts = (cumsum(~flag), cumsum(flag))
        lanes = {
            (j, t): Lane.build(menu, t, ids[flag == j])
            for j, opts in enumerate(tiers)
            for t in opts
        }
        return cls(ids, flag, counts, lanes)

    def prices(self, tiers):
        bills = [self.lanes[j, t].table.costs[self.counts[j]] for j, t in enumerate(tiers)]
        if sum(int(x.max()) for x in bills) > np.iinfo(np.int64).max // len(SEEDS):
            raise OverflowError("combined bill")
        return sum(bills)

    def plan(self, tiers, cutoff, cap):
        costs = self.prices(tiers)
        n = int(np.flatnonzero(costs[: cutoff + 1] <= cap)[-1])
        parts = tuple(self.lanes[j, t].take(int(self.counts[j][n])) for j, t in enumerate(tiers))
        return Packed(parts)


def prefix_values(ids, probability, y, fp, limit, ranks):
    """Exact realized utility at every prefix, including a shared result set."""
    merit = 2 * probability - fp * (1 - probability)
    gain = np.where(y[ids], 2, -fp)
    total = int(y.sum())
    if limit is None:
        return cumsum(np.where(merit >= 0, gain, 0)) - total
    if limit <= 0:
        raise ValueError("this diagnostic requires positive K")
    # Highest evidence breaks ties by original key, irrespective of tier or wave.
    delta = np.zeros(len(ids), dtype=np.int64)
    kept = []
    for i in np.flatnonzero(merit >= 0):
        value = (merit[i], -ranks[ids[i]], gain[i])
        if len(kept) < limit:
            heappush(kept, value)
            delta[i] = gain[i]
        elif value > kept[0]:
            delta[i] = gain[i] - heapreplace(kept, value)[2]
    return cumsum(delta) - min(total, limit)


def best_cut(fees, values, positives, minimum, cap, target, epsilon):
    """One shared deterministic upper cutoff. Each seed has its own legal packing."""
    n = fees.shape[1] - 1
    idx = np.maximum.accumulate(np.where(fees <= cap, np.arange(n + 1), 0), axis=1)
    if not np.all(idx[:, -1] >= minimum):
        return None
    if epsilon is not None:
        if idx[:, -1].min() < n or target * len(idx) - int(values[:, -1].sum()) > epsilon * len(
            idx
        ):
            return None
        k = n
    else:
        u = np.take_along_axis(values, idx, axis=1).sum(axis=0)
        c = np.take_along_axis(fees, idx, axis=1).sum(axis=0)
        eligible = np.flatnonzero(np.all(idx >= minimum[:, None], axis=0))
        tied = eligible[u[eligible] == u[eligible].max()]
        k = int(tied[c[tied].argmin()])
    j = idx[:, k]
    rows = np.arange(len(j))
    return {
        "cut": k,
        "n": n,
        "utility": int(values[rows, j].sum()),
        "bill": int(fees[rows, j].sum()),
        "read": int(j.sum()),
        "supply": int(np.minimum(target, positives[rows, j]).sum()),
    }


def rank(row, full):
    axes = (row["bill"], -row["utility"])
    return (*(axes if full else axes[::-1]), row["rule"], row["order"], row["grades"], row["cut"])


def compare(row, base, full):
    if not row or not base:
        return "only_mix" if row else "only_single" if base else "neither"
    d = base["bill"] - row["bill"] if full else row["utility"] - base["utility"]
    return "win" if d > 0 else "loss" if d < 0 else "tie"


def choose(rows, full, pool="0123"):
    ok = [r for r in rows if set(r["grades"]) <= set(pool)]

    def top(mixed):
        return min(
            (r for r in ok if (len(r["grades"]) > 1) == mixed),
            key=lambda x: rank(x, full),
            default=None,
        )

    one, mix = top(False), top(True)
    outcome = compare(mix, one, full)
    return one, mix, mix if outcome in ("only_mix", "win") else one, outcome


def verify_a(archive, key, seed, cap, fee, count, u, full):
    r = archive.pop((*key, seed))
    if r["cap_ns"] != cap or r["status"] != ("frozen" if full else "insufficient_full_reserve"):
        raise ValueError("changed A qualification")
    if full and (r["cost_ns"] != fee or r["count"] != count or r["ref"]["u"] != u):
        raise ValueError("changed A price, prefix or utility")


def fit(job):
    a, task = job
    d = load(task, "cal")
    m = d.menu
    ref, _ = labels(d)
    y = ref.astype(bool)
    mapping = catalog(task)
    probs = np.stack([mapping.apply(t, d.backend.s0[t]) for t in TI])
    keys = np.argsort(np.argsort(m.keys))
    source = a / f"cal-{task}.jsonl.gz"
    if not (a / f"cal-{task}.done").read_text().startswith(sha(source)):
        raise ValueError("bad A seal")
    archive = {(r["cell"], r["program"], r["seed"]): r for r in records(source)}
    if len(archive) != len(SEEDS) * 32 * len(SURFACES):
        raise ValueError("incomplete A cal")
    cases = {c.key: compile_query(c.contract(d.info, m.n, d.basis)) for c in SURFACES}
    rows = []
    for order in ORDERS:
        for rule in RULES:
            single = rule == "single"
            options = (TI,) if single else (TI, TI)
            queues = [Queue.build(m, s, order, rule, options) for s in SEEDS]
            positives = np.stack([cumsum(y[q.ids]) for q in queues])
            minimum = (
                np.zeros(len(SEEDS), dtype=np.int64)
                if single
                else np.array(
                    [
                        max(int(q.counts[0].searchsorted(1)), int(q.counts[1].searchsorted(1)))
                        for q in queues
                    ]
                )
            )
            for tiers in permutations(TI, len(options)):
                grades = "".join(map(str, tiers))
                prices = np.stack([q.prices(tiers) for q in queues])
                outputs = [probs[np.asarray(tiers)[q.flag.astype(int)], q.ids] for q in queues]
                utilities = {}
                for cell, p in cases.items():
                    cap = ns(p.cap)
                    fp = int(p.query.F)
                    k = p.query.limit
                    target = min(int(y.sum()), k if k is not None else m.n)
                    if (fp, k) not in utilities:
                        utilities[fp, k] = np.stack(
                            [
                                prefix_values(q.ids, pv, y, fp, k, keys)
                                for q, pv in zip(queues, outputs, strict=True)
                            ]
                        )
                    values = utilities[fp, k]
                    if rule in ("single", "parity"):
                        for i, s in enumerate(SEEDS):
                            last = int(np.flatnonzero(prices[i] <= cap)[-1])
                            verify_a(
                                archive,
                                (cell, order + "-" + grades),
                                s,
                                cap,
                                int(prices[i, last]),
                                last,
                                int(values[i, last]),
                                not p.full or last == m.n,
                            )
                    r = best_cut(
                        prices, values, positives, minimum, cap, target, p.query.epsilon_ref
                    )
                    if r is not None:
                        rows.append(
                            {
                                "task": task,
                                "cell": cell,
                                "order": order,
                                "rule": rule,
                                "grades": grades,
                                "target": target,
                                **r,
                            }
                        )
    if archive:
        raise ValueError("unverified A choices")
    return rows


def explain(rows, meta):
    by_cell = {}
    for r in rows:
        by_cell.setdefault((r["task"], r["cell"]), []).append(r)
    plans = {}
    comparison = []
    for task in meta["tasks"]:
        plans[task] = {}
        for c in SURFACES:
            group = by_cell.get((task, c.key), [])
            base, mix, picked, status = choose(group, c.minimize)
            plans[task][c.key] = {"base": base, "mix": mix, "selected": picked, "status": status}
            for pool in ("0123", *PAIRS):
                one, both, _, outcome = choose(group, c.minimize, pool)
                comparison.append(
                    {
                        "task": task,
                        "cell": c.key,
                        "pool": pool,
                        "vs_pool": outcome,
                        "vs_four": compare(both, base, c.minimize),
                        **{
                            side + "_" + k: v
                            for side, r in (("one", one), ("mix", both), ("best_single", base))
                            if r
                            for k, v in r.items()
                            if k not in ("task", "cell")
                        },
                    }
                )
    return plans, comparison


def cal_meta(a):
    meta = read(a / "manifest.json")
    version = verify_inputs()
    if (
        meta["step"] != "A"
        or meta["tasks"] != version["tasks"]
        or meta["snapshot"] != version["snapshot"]
        or meta["surface"] != PRICING
        or meta["seeds"] != list(SEEDS)
    ):
        raise ValueError("unexpected archive")
    if meta["code"] != {str(p): sha(p) for p in surface_code()}:
        raise ValueError("changed source program")
    root = Path("experiments/unified")
    extra = [root / p for p in ("model_choice.py", "MODEL_PROTOCOL.md", "public.py", "results.py")]
    extra.append(Path("eval/scoring.py"))
    return {
        "a": digest(meta),
        "tasks": meta["tasks"],
        "surface": PRICING,
        "snapshot": version["snapshot"],
        "evidence": "exploratory CPU, previously viewed development split",
        "code": {str(f): sha(f) for f in extra},
        "cal": {t: sha(a / f"cal-{t}.jsonl.gz") for t in meta["tasks"]},
    }


def train(a, out, jobs):
    meta = cal_meta(a)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        for task_rows in pool.map(fit, [(a, t) for t in meta["tasks"]]):
            rows.extend(task_rows)
    plans, comparisons = explain(rows, meta)
    write_csv(out / "cal.csv", rows)
    write_csv(out / "pairs.csv", comparisons)
    save(out / "selection.json", plans)
    save(
        out / "cal.lock.json",
        {
            "meta": meta,
            "outputs": {
                name: sha(out / name) for name in ("cal.csv", "pairs.csv", "selection.json")
            },
        },
    )


def prepare(menu, seed, picked, cap):
    order = picked["order"]
    rule = picked["rule"]
    tiers = tuple(map(int, picked["grades"]))
    cutoff = (picked["cut"] * menu.n + picked["n"] - 1) // picked["n"]
    q = Queue.build(menu, seed, order, rule, tuple((i,) for i in tiers))
    pack = q.plan(tiers, cutoff, cap)
    pack.verify(menu, cap)
    return pack


def evaluate(job):
    task, plan, root = job
    d, _ = public(task, reductions=False)
    m = d.menu
    mapping = catalog(task)
    todo = []
    results = []
    for c in SURFACES:
        p = compile_query(c.contract(d.info, m.n, d.basis))
        mapping.validate(p, m)
        cap = ns(p.cap)
        pick = plan[c.key]
        sides = [("base", pick["base"]), ("selected", pick["selected"])]
        for side, rule in sides:
            if rule is None:
                continue
            if side == "base" and pick["base"] == pick["selected"]:
                side = "both"
            elif side == "selected" and pick["base"] == pick["selected"]:
                continue
            for seed in SEEDS:
                pack = prepare(m, seed, rule, cap)
                funded = not p.full or pack.count == m.n
                row = {
                    "task": task,
                    "cell": c.key,
                    "side": side,
                    "seed": seed,
                    "n": m.n,
                    "cal_status": pick["status"],
                    "grades": rule["grades"],
                    "order": rule["order"],
                    "rule": rule["rule"],
                    "cal_cut": rule["cut"],
                    "cal_n": rule["n"],
                    "cap_ns": cap,
                    "limit": p.query.limit,
                    "epsilon": p.query.epsilon_ref,
                    "status": "frozen" if funded else "insufficient_full_reserve",
                    "spent_ns": pack.cost if funded else 0,
                    "count": pack.count if funded else 0,
                    "two": funded and sum(len(part.ids) > 0 for part in pack.parts) > 1,
                }
                todo.append((row, p, pack if funded else None))
    # Only locked decisions and public costs, not predictions, entered prepare().
    data = load(task, "test")
    if menu_digest(m, None) != menu_digest(data.menu, None):
        raise ValueError("test projection changed")
    frozen = []
    for row, p, pack in todo:
        ids = None
        if pack is not None:
            ids = dispatch(m, p, mapping, pack, data.backend)
        frozen.append((row, p.query, pack, ids))
    y, gold = labels(data)
    answers = {"ref": dict(enumerate(y.tolist())), "gold": dict(enumerate(gold.tolist()))}
    with compressed(root / f"locked-{task}.jsonl.gz") as write:
        for row, q, pack, ids in frozen:
            trace = {"parts": [], "result": []}
            if ids is not None:
                read_ids = np.concatenate([part.ids for part in pack.parts])
                trace = {
                    "parts": [
                        [part.tier, part.widths, part.cost, part.ids.tolist()]
                        for part in pack.parts
                    ],
                    "result": ids.tolist(),
                }
                available = int(y[read_ids].sum())
                if q.limit is not None:
                    available = min(q.limit, available)
                row |= {"supply": available, "returned": returns(ids)}
                detail = {label: score(q, ids, obs) for label, obs in (("ref", y), ("gold", gold))}
                check_evaluation(row | trace | detail, answers, q.F)
                for label, info in detail.items():
                    row.update({label + "_" + k: v for k, v in info.items()})
            write(row | trace)
            results.append(row)
    return results


def test(a, out, jobs):
    locked = read(out / "cal.lock.json")
    if cal_meta(a) != locked["meta"] or any(
        sha(out / f) != h for f, h in locked["outputs"].items()
    ):
        raise ValueError("changed inputs or choice")
    plans = read(out / "selection.json")
    rows = []
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        for batch in pool.map(evaluate, [(t, plans[t], out) for t in locked["meta"]["tasks"]]):
            rows.extend(batch)
    write_csv(out / "test.csv", rows)
    save(
        out / "test.lock.json",
        {
            "cal": digest(locked),
            "paths": len(rows),
            "outputs": {
                f.name: sha(f) for f in sorted(out.glob("locked-*.jsonl.gz")) + [out / "test.csv"]
            },
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("cal", "test"))
    cli.add_argument("a", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    (train if args.stage == "cal" else test)(args.a, args.out, args.jobs)
