"""Attach only calibration-side labels to frozen acquisition records offline."""

from collections import defaultdict

import pyarrow.parquet as pq

from system.layer2.structures import StrictOrderConvolution

from .calibration import fit_platt
from .loaders import frozen_s0, group_priors, manifest


def calibration_for(frozen, e16, e17, task, tiers, split):
    # E16's S0 inventory is complete, SHA-pinned and unchanged by E17 collection.
    result = [frozen_s0(e16, e17, task, tier) for tier in tiers]
    by_group = defaultdict(list)
    vectors = {}
    points = []
    for row in frozen.rows(task, tiers):
        if row["structure"] == "S1":
            by_group[row["tier"], row["requested_k"]].append(row)
        elif row["structure"] == "S4" and row["split"] == "cal":
            vectors[row["tier"], row["entity_key"]] = row["probs"]
        elif row["structure"] == "S0" and row["entity_keys"]:
            points.append(row)
    if vectors:
        labels = {r["candidate_id"]: r["label"] for r in manifest(e16, e17, task, "cal")}
        samples = defaultdict(list)
        for point in points:
            y = labels.get(point["candidate_id"])
            if y is not None:
                tier = point["tier"]
                v = [vectors[tier, key] for key in point["entity_keys"]]
                score = sum(v[0][3:]) if len(v) == 1 else StrictOrderConvolution().combine(*v)[0]
                samples[tier].append((score, y))
        for tier, pairs in samples.items():
            result.append(("S4", tier, "", *fit_platt(pairs)))
    if not by_group:
        return result
    training = defaultdict(list)
    sources = [task]
    if task.startswith("semceb_") and not any(
        r["split"] == "cal" for group in by_group.values() for r in group
    ):
        sources = sorted(t for t in frozen.meta["files"] if t.startswith("semceb_") and t != task)
    for source in sources:
        paths = (e17 / "sample_manifest/groups").glob(f"{source}__k*.parquet")
        targets = {
            r["group_key"]: r["group_label"]
            for path in paths
            for r in pq.read_table(
                path, columns=["group_key", "group_label"], filters=[("split", "=", "cal")]
            ).to_pylist()
        }
        if not targets:
            continue
        for row in frozen.rows(source, tiers):
            if row["structure"] == "S1" and row["split"] == "cal":
                training[row["tier"], row["requested_k"]].append(
                    row
                    | {
                        "group_label": targets[row["group_key"]],
                        "invalid": False,
                        "overflow": False,
                    }
                )
    for (tier, k), group in by_group.items():
        active = [r for r in group if r["split"] == split]
        result.extend(group_priors(active, training[tier, k], tier))
    return result
