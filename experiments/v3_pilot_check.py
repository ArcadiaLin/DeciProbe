"""Post hoc check of a single alternative batching rule on the two locked queues.

Run after v3_pilot verify. This command cannot replace or feed the primary selector.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from eval.v2_eval import evaluate_result, gold_labels
from experiments import v3_pilot as pilot
from experiments.main4.traces import trace_read, trace_write
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import file_hash
from system.v2.api import git_state, run_config
from system.v2.audit import audit_result


def keys(doc):
    return [r["key"] for w in doc["waves"] for r in w.get("requests", [])]


def overlap(a, b, target):
    """Split U(a)-U(b) on the common S0 domain and the remaining candidates."""

    def direct(doc):
        rows = [r for w in doc["waves"] for r in w.get("requests", []) if r["kind"] == "S0"]
        tiers = {r["members"][0]: r["tier"] for r in rows}
        if len(tiers) != len(rows) or not set(doc["returned"]) <= tiers.keys():
            raise ValueError("this decomposition requires one direct decision per judged item")
        return tiers

    left, right = direct(a), direct(b)
    la, lb = set(a["returned"]), set(b["returned"])
    common = left.keys() & right.keys()
    changed = {c for c in common if left[c] != right[c]}
    if (la ^ lb) & (common - changed):
        raise ValueError("incompatible evidence or admission rule")

    def gain(cids):
        return sum(3 * target[c] - 1 for c in cids)

    return {
        "shared": len(common),
        "changed_tier": len(changed),
        "shared_delta": gain(la & common) - gain(lb & common),
        "other_delta": gain(la - common) - gain(lb - common),
    }


def compare(primary, out, task, split, arm, surface, verify):
    cat = pilot.catalog_for(task)
    data = pilot.task_data(task, split, surface)
    check = pilot.Review(data, surface)
    original = {
        (r["program"], r["seed"]): r
        for r in pilot.load(primary / f"{split}.json")
        if r["task"] == task
    }

    def frozen(name, seed):
        p = pilot.trace_name(primary, split, task, name, seed)
        row = original[name, seed]
        if row["trace_sha256"] != file_hash(p):
            raise ValueError("modified primary trace")
        return trace_read(p), row

    records = []
    for seed in pilot.grid.SEEDS:
        cfg = pilot.config(task, split, arm, seed)
        cfg["strategy"]["args"]["w"] = 64
        cfg["params"]["batch"] = {"adaptive": False, "fixed": 64}
        path = pilot.trace_name(out, split, task, "fixed64", seed)
        if not verify:
            result = run_config(cfg, data=data, catalog=cat)
            trace_write(path, result.to_json())
        doc = trace_read(path)
        if (
            not audit_result(doc, data.bundle).ok
            or doc["overruns"]
            or doc["unfulfilled"]
            or doc["unverified"]
        ):
            raise ValueError("fixed-width trace audit failed")
        physical = check.physical(doc, "fixed64")

        base, brow = frozen(arm, seed)
        prefix = keys(base)
        full = keys(doc)
        n = min(len(prefix), len(full))
        if (
            prefix[:n] != full[:n]
            or doc["config"]["contract"] != base["config"]["contract"]
            or doc["config"]["source_config"] != cfg
            or doc["provenance"]["cost_model"] != pilot.PRICING
            or doc["provenance"]["catalog_version"] != cat.version
            or doc["config"]["params"]["batch"]["adaptive"]
            or doc["config"]["params"]["batch"]["fixed"] != 64
        ):
            raise ValueError("unexpected queue, pricing or contract change")
        targets = {
            "reference": {
                c: int(p >= 0.5)
                for c, p in check.inventory.verify(
                    pilot.Snapshot(pilot.grid.WA["snapshot"]), task, split, data.bundle
                )
                .direct[pilot.REF]
                .items()
            }
        }
        if split == "test":
            targets["gold"] = gold_labels(
                task, split, labels_dir=Path(pilot.grid.WA["features_dir"]) / "eval_labels"
            )
        metrics = evaluate_result(
            doc,
            task,
            split,
            ref_labels=targets["reference"],
            gold=targets.get("gold", {}),
            bundle=data.bundle,
            require_clean_context=True,
            inventory_check=check.inventory,
        )
        direct, drow = frozen("wave_direct", seed)
        result = {
            "task": task,
            "split": split,
            "seed": seed,
            "queue": arm,
            "calls": len(full),
            "shared_prefix": n,
            "widths": physical["widths"],
            "exec_cost": metrics["exec_cost"],
            "trace": file_hash(path),
            "stop": doc["stop_reason"],
            "cpu_seconds": doc["cpu_seconds"],
        }
        for source, y in targets.items():
            if metrics[source]["n_labeled"] != len(doc["decisions"]):
                raise ValueError("incomplete labels")
            a = overlap(direct, base, y)
            b = overlap(direct, doc, y)
            for part, ref in ((a, brow), (b, metrics)):
                if (
                    part["other_delta"] + part["shared_delta"]
                    != drow[source]["utility"] - ref[source]["utility"]
                ):
                    raise ValueError("inconsistent decomposition")
            result[source] = {
                "metrics": metrics[source],
                "direct_minus_B": a,
                "direct_minus_fixed64": b,
            }
        records.append(result)
    print(split, task, arm, [r["reference"]["metrics"]["utility"] for r in records], flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    inputs = pilot.inputs_id()
    chosen = pilot.check_lock(args.primary, inputs)
    surface = HardwareCostSurface.load(pilot.SURFACE)
    binding = {
        "script": file_hash(Path(__file__)),
        "selection": file_hash(args.primary / "selection.json"),
        "original": file_hash(args.primary / "test.json"),
        "target_width": 64,
    }
    primary_report = pilot.load(args.primary / "diagnostics.json")
    if (
        primary_report["test_sha256"] != binding["original"]
        or primary_report["selection_sha256"] != binding["selection"]
    ):
        raise ValueError("mismatched primary results")
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=False)
        pilot.write(args.out / "manifest.json", {"git": git_state(), "binding": binding})
    elif pilot.load(args.out / "manifest.json")["binding"] != binding:
        raise ValueError("changed diagnostic inputs")
    for split in ("cal", "test"):
        if not args.verify:
            (args.out / split).mkdir()
        records = []
        for task in pilot.TASKS:
            records.extend(
                compare(
                    args.primary,
                    args.out,
                    task,
                    split,
                    chosen[task]["baseline"],
                    surface,
                    args.verify,
                )
            )
        target = args.out / f"{split}.json"
        if args.verify:
            if records != pilot.load(target):
                raise ValueError("changed diagnostic records")
        else:
            pilot.write(target, records)


if __name__ == "__main__":
    main()
