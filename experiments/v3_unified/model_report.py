"""Tabulate locked model-pair choices and give an offline interactive example."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .common import digest, encode, read, save
from .data import sha
from .protocol import SEEDS
from .results import write_csv

SAME = {"bal-30": "bal", "epsilon-150": "direct", "limit-30": "limit"}


def csv_rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def policy(r):
    if r is None:
        return None
    return "-".join((r["grades"], r["order"], r["rule"], str(r["cut"]), str(r["n"])))


def aggregate(rows):
    if sorted(int(r["seed"]) for r in rows) != list(SEEDS):
        raise ValueError("missing or duplicate seed")
    if not all(r["status"] == "frozen" for r in rows):
        return {"met": False, "executed": False}
    stats = {
        k: fmean(float(r[k]) for r in rows)
        for k in ("ref_u", "gold_u", "ref_loss", "count", "supply", "spent_ns")
    }
    stats["two"] = sum(r["two"] == "True" for r in rows)
    for tag in ("ref_norm", "gold_norm"):
        stats[tag] = fmean(float(r[tag]) for r in rows) if all(r[tag] for r in rows) else None
    stats["met"] = not rows[0]["epsilon"] or stats["ref_loss"] <= float(rows[0]["epsilon"])
    stats["executed"] = True
    stats["cost"] = stats.pop("spent_ns") / 1e9
    stats["within_loss"] = 2 * stats["supply"] - float(rows[0]["ref_slots"]) - stats["ref_u"]
    if stats["within_loss"] < -1e-9:
        raise ValueError("supply below true positives")
    return stats


def compare(s, b, full):
    if s is None and b is None:
        return "unresolved"
    if b is None:
        return "sole_pass" if s["met"] else "sole_fail"
    if not s["met"]:
        return "base_only" if b["met"] else "both_failed"
    if not b["met"]:
        return "mixed_only"
    gap = b["cost"] - s["cost"] if full else s["ref_u"] - b["ref_u"]
    return "win" if gap > 1e-10 else "loss" if gap < -1e-10 else "tie"


def cells(root, report):
    choices = read(root / "selection.json")
    groups = defaultdict(list)
    for r in csv_rows(root / "test.csv"):
        groups[r["task"], r["cell"], r["side"]].append(r)
    prior = {
        (r["task"], r["case"]): r
        for r in csv_rows(report / "cells.csv")
        if r["pool"] == "all" and r["case"] in SAME.values()
    }
    result = []
    for task, plan in choices.items():
        for cell, d in plan.items():
            single = d["base"]
            pick = d["selected"]
            full = cell.startswith("epsilon")
            out = {
                "task": task,
                "cell": cell,
                "cal_status": d["status"],
                "single": policy(single),
                "best_pair": policy(d["mix"]),
                "chosen": policy(pick),
                "adopted": pick != single,
            }
            records = []
            sides = {}
            for key, arm in (("base", single), ("selected", pick)):
                if not arm:
                    continue
                if key == "selected" and pick == single:
                    sides[key] = sides["base"]
                    continue
                records = groups.pop((task, cell, "both" if pick == single else key))
                sides[key] = aggregate(records)
            b, s = sides.get("base"), sides.get("selected")
            if records:
                out["cap"] = int(records[0]["cap_ns"]) / 1e9
                out["epsilon"] = float(records[0]["epsilon"]) if records[0]["epsilon"] else None
            out["outcome"] = compare(s, b, full)
            for side, values in sides.items():
                out.update({side + "_" + k: v for k, v in values.items()})
            if s and b and s["executed"] and b["executed"]:
                out["availability"] = 2 * (s["supply"] - b["supply"])
                out["correction"] = b["within_loss"] - s["within_loss"]
                out["delta_ref"] = s["ref_u"] - b["ref_u"]
                out["delta_gold"] = s["gold_u"] - b["gold_u"]
                out["saving"] = b["cost"] - s["cost"]
                if abs(out["delta_ref"] - out["availability"] - out["correction"]) > 1e-9:
                    raise ValueError("gap identity")
            if cell in SAME:
                c = prior.pop((task, SAME[cell]))
                if not records or (
                    abs(out["cap"] - float(c["cap_s"])) > 1e-12
                    or (out["epsilon"] or 0) != float(c["epsilon"] or 0)
                    or (records[0]["limit"] or "0") != (c["k"] or "0")
                ):
                    raise ValueError("cross-report comparison not aligned")
                v = {
                    "ref_u": float(c["selected_ref_u"]),
                    "cost": float(c["selected_spent_s"]),
                    "met": c["selected_met"] == "True",
                }
                out["c_program"] = c["selected"]
                out["c_vs_selected"] = compare(v, s, full)
                out["c_gold_delta"] = float(c["selected_gold_u"]) - s["gold_u"]
                out["c_met"] = v["met"]
            result.append(out)
    if groups or prior or len(result) != 324:
        raise ValueError("incomplete report")
    return result


def build(root, report, output):
    lock = read(root / "test.lock.json")
    cal = read(root / "cal.lock.json")
    if lock["cal"] != digest(cal) or any(
        sha(root / path) != h for w in (cal, lock) for path, h in w["outputs"].items()
    ):
        raise ValueError("invalid M report")
    original = read(report / "report.json")
    if original["files"]["cells.csv"] != sha(report / "cells.csv"):
        raise ValueError("C report modified")
    out = cells(root, report)
    pairs = [
        {k: r[k] for k in ("task", "cell", "pool", "vs_four", "vs_pool", "mix_rule", "mix_grades")}
        for r in csv_rows(root / "pairs.csv")
        if r["pool"] != "0123"
    ]
    if len(pairs) != 1944:
        raise ValueError("pair inventory incomplete")
    template = Path(__file__).with_name("model_report.html")
    body = template.read_text()
    payload = encode({"cells": out, "pairs": pairs}).replace("<", r"\u003c")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "comparison.csv", out)
    (output / "model-choice.html").write_text(body.replace("__PAYLOAD__", payload))
    save(
        output / "report.json",
        {
            "test": digest(lock),
            "c_report": digest(original),
            "code": sha(Path(__file__)),
            "template": sha(template),
            "outputs": {f.name: sha(f) for f in output.iterdir() if f.is_file()},
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.root, args.report, args.output)
