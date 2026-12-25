"""Aggregate locked programs. Read-only input, fresh aggregate reports, no inference."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

from eval import scoring

from .common import digest, read, records, save
from .competition import bundle, cells, check_finished, code, stage_digest
from .data import inventory, ordered, sha
from .data import read as parquet
from .metrics import returns
from .protocol import MAIN, NAMES, SEEDS

NS = 10**9
META = ("logical", "direct")
ACTUAL = ("u", "loss", "norm", "precision", "recall", "f1", "tp", "fp", "m", "slots")


def mean(xs):
    usable = [x for x in xs if x is not None]
    return fmean(usable) if usable else None


def minus(a, b):
    return a - b if a is not None and b is not None else None


@lru_cache(maxsize=3)
def _evaluation(task):
    # Used after verification of the test lock. Key positions match the
    # candidate-ID order of both independently constructed menus.
    c = parquet("candidates", task, "test").sort_by([("candidate_id", "ascending")])
    table = ordered(parquet("eval_gold", task, "test"), "cid", tuple(c["cid"].to_pylist()))
    return {
        k: dict(enumerate(map(int, table[field].to_pylist())))
        for k, field in (("gold", "label"), ("ref", "reference_9b"))
    }


def check_evaluation(doc, answers, fp):
    fields = {
        "u": "utility",
        "norm": "u_norm",
        "precision": "precision",
        "recall": "recall",
        "m": "M",
        "slots": "satisfiable_quota",
        "tp": "tp",
        "fp": "fp",
    }
    k = doc["limit"]
    for target, labels in answers.items():
        if len(labels) != doc["n"]:
            raise ValueError("reference or gold does not cover the candidate domain")
        evaluated = scoring.score(doc["result"], labels, float("inf") if k is None else k, 1, fp, 1)
        if any(doc[target][key] != evaluated[other] for key, other in fields.items()):
            raise ValueError(f"{target} differs from eval.scoring")


def result(value):
    if value is None:
        return "missing"
    return "win" if value > 0 else "loss" if value < 0 else "tie"


def write_csv(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def signal(doc):
    waves = doc["waves"]
    info = [e for e in doc["events"] if e["kind"] == "information"]
    route = next((e for e in doc["events"] if e["kind"] == "routing"), {})
    fresh = [t for k, t, p, *_ in waves if p in ("scan", "probe", "reduce")]
    direct = [t for k, t, p, *_ in waves if p in ("scan", "probe")]
    direction = [r["direction"] for r in info if r.get("direction")]
    tiers = [r["tier"] for r in info if r.get("tier") is not None]
    probes = [p for e in info for p in e["probes"]]

    def changes(xs):
        return sum(a != b for a, b in pairwise(xs))

    counts = Counter()
    verified = set()
    for kind, t, purpose, ids, _, _ in waves:
        counts[kind] += len(ids)
        counts[purpose] += len(ids)
        counts[t] += len(ids)
        if purpose == "verify":
            verified.update(ids)
        if purpose == "upgrade":
            counts["group_review"] += len(verified.intersection(ids))
    if counts["anchor"] != sum(e["anchor"] is not None for e in info):
        raise ValueError("purchase not supported by a logged decision")
    if any(
        (
            e["gain"] is None
            or e["gain"] <= 0
            or not (e["map_ready"] or (e["information_gain"] or 0) > 0)
        )
        for e in info
        if e["anchor"] is not None
    ):
        raise ValueError("missing positive net information decision")
    return {
        "waves": len(waves),
        "initial_tier": NAMES[fresh[0]] if fresh else "",
        "last_tier": NAMES[fresh[-1]] if fresh else "",
        "primary_changes": changes(fresh),
        "scan_changes": changes(direct),
        "has_primary_change": int(changes(fresh) > 0),
        "has_scan_change": int(changes(direct) > 0),
        "proposed_tier_changes": changes(tiers),
        "direction_changes": changes(direction),
        "has_direction_change": int(changes(direction) > 0),
        "initial_direction": direction[0] if direction else "",
        "last_direction": direction[-1] if direction else "",
        "information": len(info),
        "screened": len(probes),
        "pure_review": sum(x[3] == "execution_review_only" for x in probes),
        "maps": sum(e["kind"] == "mapping" for e in doc["events"]),
        "has_map": int(any(e["kind"] == "mapping" for e in doc["events"])),
        "displaced": route.get("removals", 0),
        "has_anchor": int(counts["anchor"] > 0),
        "group_review": counts["group_review"],
        "saturated": int(doc["stop"] == "reference_saturated"),
        "first_fill": int(doc["stop"] == "quota_filled"),
        **{
            k: counts[k]
            for k in ("S0", "S1", "S2", "scan", "reduce", "probe", "verify", "upgrade", "anchor")
        },
        **{f"calls_{t}": counts[t] for t in range(4)},
    }


def matching(a, b):
    """Compare physical identities even when distinct policy names tie."""

    def requests(x):
        # Purpose and order cannot affect the frozen per-request readout.
        return Counter((kind, t, i) for kind, t, _, ids, _, _ in x["waves"] for i in ids)

    def schedule(x):
        return [(k, t, ids) for k, t, _, ids, _, _ in x["waves"]]

    totals = Counter()
    for left, right in zip(a, b, strict=True):
        if left["seed"] != right["seed"]:
            raise ValueError("unpaired comparison")
        batches = left is right or schedule(left) == schedule(right)
        same_result = left is right or set(left["result"]) == set(right["result"])
        same_fee = (left["spent"], left["tune"]) == (right["spent"], right["tune"])
        totals["same_waves"] += batches
        totals["same_requests"] += batches or requests(left) == requests(right)
        totals["same_return"] += same_result
        totals["same_charge"] += same_fee
        totals["same_return_charge"] += same_fee and same_result
    return dict(totals)


def tabulate(rows):
    return "|".join(f"{k}={v}" for k, v in sorted(Counter(rows).items()) if k != "")


def summarize_arm(name, plans, spec, paths, context, estimate):
    if sorted(x["seed"] for x in paths) != list(SEEDS):
        raise ValueError("incomplete paths")
    d = plans["decision"]
    if name not in plans["test_set"] or name in d["blocked"]:
        raise ValueError("unapproved evaluation")
    q = plans["epsilon"]
    loss = mean(x["ref"]["loss"] for x in paths)
    prior = estimate["source"] == "prior_increment_only"
    limits = plans["limit"]
    cap = plans["cap"]
    for x in paths:
        if (x["n"], x["cap"], x["epsilon"], x["limit"], x["status"], x["verified"]) != (
            plans["n"],
            cap,
            q,
            limits,
            "frozen",
            True,
        ):
            raise ValueError("invalid population or status")
        if (
            x["spent"] > cap
            or x["tune"] > plans["tune_limit"]
            or x["forecast"] != d["forecasts"].get(name)
            or (q is not None and (x["forecast"] is None or x["forecast"] > q))
        ):
            raise ValueError("cap/qualification violation")
    info = [signal(x) for x in paths]
    labels = {"initial_tier", "last_tier", "initial_direction", "last_direction"}
    telem = {
        k: tabulate(x[k] for x in info) if k in labels else mean(x[k] for x in info)
        for k in info[0]
    }
    metrics = {}
    for key in ("ref", "gold"):
        for field in ACTUAL:
            values = [x[key][field] for x in paths]
            metrics[key + "_" + field] = mean(values)
            if field in ("norm", "precision", "recall", "f1"):
                metrics[key + "_" + field + "_n"] = sum(v is not None for v in values)
    pred_loss = None if prior else mean(estimate["losses"]) * plans["n"]
    return {
        **context,
        "program": name,
        "kind": spec[0],
        "family": spec[1],
        "is_baseline": spec[2],
        "selected": name == d["selected"],
        "selected_baseline": name == d["baseline"],
        "champion": name == d["families"].get(spec[1]),
        "role": ",".join(k for k, v in plans["comparators"].items() if v == name),
        "prior_only": prior,
        "predicted_source_utility": mean(estimate["utilities"]) if not prior else None,
        "predicted_empty_increment": mean(estimate["utilities"]) if prior else None,
        "predicted_loss": pred_loss,
        "predicted_s": mean(estimate["fees"]) * plans["n"] / NS,
        "loss_error": minus(loss, pred_loss),
        "met": q is None or loss <= q + 1e-12,
        "paths_met": sum(q is None or x["ref"]["loss"] <= q + 1e-12 for x in paths),
        "spent_s": mean(x["spent"] for x in paths) / NS,
        "tune_s": mean(x["tune"] for x in paths) / NS,
        "exec_s": mean(x["spent"] - x["tune"] for x in paths) / NS,
        "budget_used": mean(x["spent"] / cap if cap else 0 for x in paths),
        "cpu_ms": mean(x["cpu"] for x in paths) * 1000,
        "wall_ms": mean(x["wall"] for x in paths) * 1000,
        "returned": mean(len(x["result"]) for x in paths),
        "judged": mean(x["judged"] for x in paths),
        "closed": mean(x["closed"] for x in paths),
        "untouched": mean(x["n"] - x["judged"] - x["closed"] for x in paths),
        "stops": tabulate(x["stop"] for x in paths),
        "distinct_outputs": len({x["returned"] for x in paths}),
        **metrics,
        **telem,
    }


def compare(ctx, a, b):
    minimize = ctx["case"] in META
    result_pair = {}
    for prefix, arm in (("selected", a), ("baseline", b)):
        result_pair[prefix] = arm["program"] if arm else None
        for key in (
            "kind",
            "family",
            "met",
            "paths_met",
            "spent_s",
            "tune_s",
            "cpu_ms",
            "wall_ms",
            "predicted_loss",
            "predicted_s",
            "loss_error",
            "ref_loss",
            "ref_u",
            "ref_norm",
            "gold_u",
            "gold_norm",
            "ref_precision",
            "gold_precision",
            "ref_recall",
            "gold_recall",
            "ref_f1",
            "gold_f1",
            "returned",
            "judged",
            "closed",
            "stops",
            "has_scan_change",
            "has_primary_change",
            "has_map",
            "has_anchor",
            "has_direction_change",
            "displaced",
            "saturated",
            "first_fill",
            "verify",
            "S1",
            "S2",
            "upgrade",
            "group_review",
        ):
            result_pair[prefix + "_" + key] = arm[key] if arm else None
    status = "both_met"
    if not a:
        status = (
            "infeasible_direct_cost"
            if ctx.get("status") == "infeasible_direct_cost"
            else "unresolved"
        )
    elif not b:
        status = "no_baseline"
    elif not (a["met"] and b["met"]):
        status = (
            "both_failed"
            if not (a["met"] or b["met"])
            else "selected_only"
            if a["met"]
            else "baseline_only"
        )
    pair = bool(a and b)
    comparable = status == "both_met"
    cost = b["spent_s"] - a["spent_s"] if pair else None
    ref = a["ref_u"] - b["ref_u"] if pair else None
    gold = a["gold_u"] - b["gold_u"] if pair else None
    diff = cost if minimize else ref
    return {
        **ctx,
        **result_pair,
        "retained": bool(pair and a["program"] == b["program"]),
        "quality_status": status,
        "comparable": comparable,
        "outcome": result(diff) if comparable else status,
        "ref_outcome": result(ref),
        "gold_outcome": result(gold),
        "opposite": bool(pair and ref * gold < 0),
        "saved_s": cost,
        "saving": cost / b["spent_s"] if pair and b["spent_s"] else None,
        "delta_ref_u": ref,
        "delta_gold_u": gold,
        **{
            f"delta_{k}_norm": minus(a[k + "_norm"], b[k + "_norm"]) if pair else None
            for k in ("ref", "gold")
        },
        "delta_ref_per_1k": 1000 * ref / ctx["n"] if pair else None,
        "delta_gold_per_1k": 1000 * gold / ctx["n"] if pair else None,
    }


def one_cell(job):
    root, path, identity, sources = job
    meta = check_finished(path, identity)
    chosen = read((root / "plan" / path.relative_to(root / "test")).with_suffix(".json"))
    plans = chosen["locked"]
    if digest(plans) != meta["locked"]:
        raise ValueError("different locked program")
    task, pool, env = meta["task"], meta["pool"], meta["source"]
    if env == "explicit_grid":
        estimates = plans["prior_grid"]
    else:
        estimates = read((root / "cal" / env / path.name).with_suffix(".json"))["estimates"]
    if digest(estimates) != plans["estimates"]:
        raise ValueError("forecast drift")
    d = plans["decision"]
    name = meta["cell"].split("-")[0]
    ctx = {
        "task": task,
        "source": sources[task],
        "case": name,
        "pool": pool,
        "prior": env,
        "n": plans["n"],
        "k": plans["limit"],
        "epsilon": plans["epsilon"],
        "cap_s": plans["cap"] / NS,
        "tune_cap_s": plans["tune_limit"] / NS,
        "plan_ms": 1000 * chosen["planning_cpu"],
    }
    groups = defaultdict(list)
    for doc, fields in zip(records(bundle(path)), meta["rows"], strict=True):
        if (
            any(doc[k] != v for k, v in fields.items())
            or returns(doc["result"]) != fields["returned"]
        ):
            raise ValueError("report differs from stored path")
        check_evaluation(doc, _evaluation(task), 5 if name == "joint" else 1)
        groups[doc["program"]].append(doc)
    if sorted(groups) != plans["test_set"]:
        raise ValueError("test programs changed")
    details = {
        k: summarize_arm(k, plans, plans["menu"][k], rows, ctx, estimates[k])
        for k, rows in groups.items()
    }
    blocked = Counter(d["blocked"].values())
    ctx.update(
        status=d["status"],
        generated=len(plans["menu"]),
        eligible=len(plans["menu"]) - len(d["blocked"]),
        missing_estimate=blocked["missing policy estimate"],
        predicted_fail=blocked["predicted loss above tolerance"],
        short_reserve=blocked["insufficient completion reserve"],
        tested=len(details),
    )
    main = compare(ctx, details.get(d["selected"]), details.get(d["baseline"]))
    if d["selected"] and d["baseline"]:
        main.update(matching(groups[d["selected"]], groups[d["baseline"]]))
    # Diagnostic only. All compared plans have already passed ex ante checks.
    # Do not treat this smaller, locked set as an oracle over the true library.
    usable = [a for a in details.values() if a["met"]]

    def best(is_baseline):
        subset = [a for a in usable if a["is_baseline"] == is_baseline]

        def rank(a):
            return (
                (a["spent_s"], -a["ref_u"]) if name in META else (-a["ref_u"], a["spent_s"])
            ) + (a["program"],)

        return min(subset, key=rank) if subset else None

    a, b = best(False), best(True)
    oracle = compare(ctx, a, b)
    main.update(
        best_tested_extension=oracle["selected"],
        best_tested_baseline=oracle["baseline"],
        best_tested_comparison=oracle["outcome"],
        best_tested_delta=oracle["saved_s"] if name in META else oracle["delta_ref_u"],
        vs_best_tested_baseline=compare(ctx, details.get(d["selected"]), b)["outcome"],
    )
    # Alternative comparisons use independent ledgers under the exact same Q.
    controls = []
    byrole = {
        "selected__" + key: (d["selected"], program)
        for key, program in (plans["comparators"] | d["families"]).items()
    }
    byrole.update(
        {
            "value__reuse": ("Adaptive/value", "Adaptive/reuse"),
            "entity__slots": ("Adaptive/entity", "Adaptive/slots"),
            "hybrid__entity_or_slots": (
                "Adaptive/hybrid",
                "Adaptive/entity" if "Adaptive/entity" in details else "Adaptive/slots",
            ),
            "reuse__static": (
                "Adaptive/reuse",
                next(
                    (
                        k
                        for k in ("Adaptive/hybrid", "Adaptive/entity", "Adaptive/slots")
                        if k in details
                    ),
                    None,
                ),
            ),
            "group__direct": ("Mixed/group/1", "Mixed/direct/1"),
        }
    )
    for key, (left, right) in byrole.items():
        if left in details and right in details:
            controls.append({"contrast": key, **compare(ctx, details[left], details[right])})
    return main, list(details.values()), controls


def summarize(rows, scope):
    """Each source receives equal weight under the source macro."""
    counts = Counter(x["outcome"] for x in rows)
    valid = [x for x in rows if x["comparable"]]
    paired = [x for x in rows if x["selected"] and x["baseline"]]

    def avg(group, k):
        if scope.startswith("source"):
            buckets = defaultdict(list)
            for x in group:
                buckets[x["source"]].append(x[k])
            return mean(mean(g) for g in buckets.values())
        return mean(x[k] for x in group)

    item = {
        "scope": scope,
        "tasks": len(rows),
        "sources": len({x["source"] for x in rows}),
        "comparable_sources": len({x["source"] for x in valid}),
        "comparable": len(valid),
        "paired": len(paired),
        "reuse": sum(x["retained"] for x in rows),
        "new_selection": sum(bool(x["selected"]) and not x["retained"] for x in rows),
        **{
            k: counts[k]
            for k in (
                "win",
                "tie",
                "loss",
                "selected_only",
                "baseline_only",
                "both_failed",
                "no_baseline",
                "unresolved",
                "infeasible_direct_cost",
            )
        },
        "ref_gold_reversals": sum(x["opposite"] for x in valid),
        **{
            f"{target}_{outcome}": sum(x[target + "_outcome"] == outcome for x in valid)
            for target in ("ref", "gold")
            for outcome in ("win", "tie", "loss")
        },
    }
    if "best_tested_comparison" in rows[0]:
        for k in (
            "same_waves",
            "same_requests",
            "same_return",
            "same_charge",
            "same_return_charge",
        ):
            item[k] = sum(x[k] == len(SEEDS) for x in paired)
        item.update(
            {
                f"best_tested_{k}": sum(x["best_tested_comparison"] == k for x in rows)
                for k in ("win", "tie", "loss")
            }
        )
    for side in ("selected", "baseline"):
        issued = [x for x in rows if x[side]]
        item[side + "_issued"] = len(issued)
        item[side + "_met_count"] = sum(x[side + "_met"] for x in issued)
        item[side + "_met_paths"] = sum(x[side + "_paths_met"] for x in issued)
        item[side + "_total_paths"] = len(issued) * len(SEEDS)
        for col in (
            "met",
            "cpu_ms",
            "wall_ms",
            "has_anchor",
            "has_scan_change",
            "has_map",
            "has_direction_change",
            "displaced",
            "loss_error",
        ):
            item[side + "_" + col] = avg(issued, side + "_" + col)
        for col in ("ref_norm", "gold_norm", "spent_s", "tune_s", "judged", "closed"):
            item["paired_" + side + "_" + col] = avg(valid, side + "_" + col)
    for k in (
        "delta_ref_norm",
        "delta_gold_norm",
        "delta_ref_per_1k",
        "delta_gold_per_1k",
        "saved_s",
        "saving",
    ):
        item[k] = avg(valid, k)
        item[k + "_n"] = sum(x[k] is not None for x in valid)
    item["planning_cpu_ms"] = avg(rows, "plan_ms")
    return item


def summary(rows):
    bycell = defaultdict(list)
    for r in rows:
        bycell[r["case"], r["pool"]].append(r)
    for (case, pool), group in bycell.items():
        for scope in ("task", "source", "task_no_biodex", "source_no_biodex"):
            selected = [
                r
                for r in group
                if r["task"] != "biodex_reaction" or not scope.endswith("no_biodex")
            ]
            if selected:
                yield {"case": case, "pool": pool, **summarize(selected, scope)}


def pool_differences(cases):
    """Expansion compares actual selections, not nested hindsight frontiers."""
    all_pool = {(r["task"], r["case"]): r for r in cases if r["pool"] == "all"}
    for r in cases:
        if r["pool"] == "all":
            continue
        left = all_pool[r["task"], r["case"]]
        for k in ("k", "n", "epsilon", "prior", "cap_s", "tune_cap_s"):
            if left[k] != r[k]:
                raise ValueError(f"not comparable across deployment masks: {k}")
        row = {k: r[k] for k in ("task", "case", "pool", "source", "cap_s")}
        for side in ("selected", "baseline"):
            full = bool(left[side + "_met"])
            small = bool(r[side + "_met"])
            objective = "spent_s" if r["case"] in META else "ref_u"
            for key in ("spent_s", "ref_u", "gold_u", "ref_norm", "gold_norm"):
                row[side + "_" + key] = minus(left[side + "_" + key], r[side + "_" + key])
            value = row[side + "_" + objective]
            outcome = (
                result(-value if objective == "spent_s" else value)
                if full and small
                else ("only_all" if full else "only_mask" if small else "neither")
            )
            row[side + "_outcome"] = outcome
            row[side + "_all"] = left[side]
            row[side + "_mask"] = r[side]
        yield row


def verify(root):
    doc = read(root / "manifest.json")
    if doc["step"] != "C" or doc["seeds"] != list(SEEDS):
        raise ValueError("not a C development comparison")
    if doc["code"] != {str(p): sha(p) for p in code()}:
        raise ValueError("changed or missing C sources, use the matching checkout")
    identity = digest(doc)
    for key in ("cal", "plan", "test"):
        prior = identity
        identity = stage_digest(root, key, identity)
        if identity != read(root / (key + ".lock.json"))["digest"]:
            raise ValueError("incomplete lock")
    return prior, identity


def run(root, out, jobs):
    if jobs < 1:
        raise ValueError("need at least one process")
    prior, identity = verify(root)
    out.mkdir(parents=True, exist_ok=False)
    sources = {r["task"]: r["source"] for r in inventory()}
    todo = [(root, p, prior, sources) for p in cells(root, "test")]
    main, arms, controls = [], [], []
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        for row, alternatives, comparisons in pool.map(one_cell, todo):
            main.append(row)
            arms.extend(alternatives)
            controls.extend(comparisons)
    order = {c.name: i for i, c in enumerate(MAIN)}
    tables = {
        "cells": main,
        "arms": arms,
        "controls": controls,
        "pools": list(pool_differences(main)),
    }
    for key, data in tables.items():
        data.sort(
            key=lambda r: (
                order[r["case"]],
                r["pool"],
                r["task"],
                r.get("program", ""),
                r.get("contrast", ""),
            )
        )
        write_csv(out / (key + ".csv"), data)
    write_csv(out / "summary.csv", list(summary(main)))
    save(
        out / "report.json",
        {
            "test_lock": identity,
            "queries": len(main),
            "tested_programs": len(arms),
            "test_paths": len(SEEDS) * len(arms),
            "script": sha(Path(__file__)),
            "official_scorer": sha(Path(scoring.__file__)),
            "files": {p.name: sha(p) for p in sorted(out.glob("*.csv"))},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.out, args.jobs)
