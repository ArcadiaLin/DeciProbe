"""§2.1. Label-side diagnostics on development rows; no counterfactual DM predictions."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sl = import_module("experiments.e17-operator-structure.src.slices")


def assign(df, feature, specs):
    if feature == "single":
        return np.zeros(len(df), int)
    zero = feature in ("bm25", "keyword_overlap")
    if specs:
        variant = "zero_bucket_then_quantile" if zero else "quantile"
        spec = specs[f"{feature}__{variant}__k4"]
    else:
        values = df[feature].to_numpy(float)
        zero = zero and np.any(values <= 0)
        bins = 4 - int(zero)
        fit = values[values > 0] if zero else values
        cuts = np.quantile(fit, np.arange(1, bins) / bins) if len(fit) else []
        spec = {
            "kind": "1d",
            "edges": sorted(set(([0] if zero else []) + list(cuts))),
            "has_zero_bucket": zero,
        }
    bucket = sl.assign_buckets(df, feature, spec)
    assert (bucket >= 0).all()
    return bucket


def compare_predicates(a, b):
    """Hold candidate and bucket membership fixed before changing labels."""
    if not a.index.is_unique or not b.index.is_unique or set(a.index) != set(b.index):
        raise ValueError("paired sources differ")
    b = b.loc[a.index]
    if not (a.label + b.label == 1).all():
        raise ValueError("labels are not complementary")
    return a.assign(other_label=b.label, other_bucket=b.bucket, other_score=b.bge_m3_cos)


def main(out):
    manifest = json.loads((out / "manifest.json").read_text())
    plan = manifest["plan"]
    cfg = sl.load_config(Path(plan["e17"]))
    sl.check_protocol(cfg)
    specs = sl.load_bucket_definitions(cfg)
    tasks = {t["id"]: t for t in sl.load_e16_tasks(cfg)}
    rows = []
    by_task = {}
    targets = set(manifest["base"]["groups"]) | {
        t for pair in plan["paired_predicates"] for t in pair
    }
    for task in sorted(targets):
        meta = tasks[task]
        frame = sl.load_task_frame(cfg, meta)
        sides = sl.resolve_group_sides(
            meta, frame, sl.measure_sides(meta, frame), allow_long_member_side=True
        )
        df = frame[frame.split == "test"].merge(
            sl.load_task_features(cfg, task)[["candidate_id", *plan["features"][1:]]],
            on="candidate_id",
            validate="one_to_one",
            how="left",
        )
        assert df.label.notna().all()
        for feature in plan["features"]:
            # E16 did not freeze keyword boundaries for Enron. Never refit on test.
            if task.startswith("enron_") and feature == "keyword_overlap":
                continue
            df["bucket"] = assign(df, feature, specs.get(task))
            if feature == "bge_m3_cos":
                by_task[task] = df.set_index("source_candidate_key")[
                    ["bucket", "label", "bge_m3_cos"]
                ].copy()
            for bucket, cell in df.groupby("bucket"):
                for k in manifest["base"]["k"]:
                    groups = sl.form_groups(
                        meta,
                        cell,
                        bucket_id=str(bucket),
                        k=k,
                        seed=cfg["seed"],
                        sides=sides,
                        max_prefill_tokens=cfg["serving"]["max_prefill_tokens"],
                    )
                    counts = [sum(g["member_labels"]) for g in groups if g["group_size"] > 1]
                    tail = sum(g["group_size"] == 1 for g in groups)
                    rows.append(
                        {
                            "task": task,
                            "feature": feature,
                            "bucket": bucket,
                            "k": k,
                            "n": len(cell),
                            "pos": cell.label.sum(),
                            "rate": cell.label.mean(),
                            "groups": len(counts),
                            "tail": tail,
                            "empty": counts.count(0),
                            "single": counts.count(1),
                            "multi": sum(x > 1 for x in counts),
                            # Perfect routing counts include the S0 cost of singletons.
                            "skip_empty": sum(
                                g["group_size"]
                                for g in groups
                                if g["group_size"] > 1 and not any(g["member_labels"])
                            ),
                            "skip_single": sum(
                                g["group_size"] - 1 for g in groups if sum(g["member_labels"]) == 1
                            ),
                        }
                    )
    paired = []
    for first, second in plan["paired_predicates"]:
        for left, right in [(first, second), (second, first)]:
            data = compare_predicates(by_task[left], by_task[right])
            for bucket, part in data.groupby("bucket"):
                paired.append(
                    {
                        "anchor": left,
                        "other": right,
                        "bucket": bucket,
                        "n": len(part),
                        "rate": part.label.mean(),
                        "flip": part.other_label.mean(),
                        "same_bucket": (part.bucket == part.other_bucket).sum(),
                        "same_score": (part.bge_m3_cos == part.other_score).sum(),
                    }
                )
    pd.DataFrame(rows).to_csv(out / "density.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "direction.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    main(cli.parse_args().folder)
