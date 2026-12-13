"""I/O boundary. Only allowlisted data crosses into system. Never pass raw rows to a policy."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite, isnan
from pathlib import Path

import pyarrow.parquet as pq

from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.loaders.e16_e17 import frozen_bundle, read_rates
from system.layer2.backends.loaders.schema import build_bundle

from .calibration import fit_platt


@dataclass(frozen=True)
class EvalTruth:
    labels: dict[str, int | None]
    clusters: dict[str, str]


def records(data):
    if data is None:
        return []
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.suffix == ".parquet":
            return pq.read_table(path).to_pylist()
        with path.open() as f:
            return [json.loads(l) for l in f if l.strip()]
    if hasattr(data, "to_dict"):
        return data.to_dict("records")
    if isinstance(data, Mapping):
        if "tier" in data or "candidate_id" in data:
            first = data.get("tier", data.get("candidate_id"))
            if isinstance(first, (tuple, list)):
                return [dict(zip(data, vals)) for vals in zip(*data.values(), strict=True)]
            return [data]
        return [dict(v, candidate_id=k) for k, v in data.items()]
    return list(data)


def project(rows, fields):
    keys = fields.split()
    return [
        {
            k: r[k]
            for k in keys
            if k in r and r[k] is not None and not (isinstance(r[k], float) and isnan(r[k]))
        }
        for r in rows
    ]


def truth_for(items):
    labels = {}
    clusters = {}
    for r in items:
        cid = str(r["candidate_id"])
        y = r.get("label")
        if y is None or (isinstance(y, float) and isnan(y)):
            labels[cid] = None
        elif y in (0, 1):
            labels[cid] = int(y)
        else:
            raise ValueError(f"invalid label {cid}")
        clusters[cid] = str(r.get("group_id", cid))
    return EvalTruth(labels, clusters)


ITEM = "candidate_id prior text entity_keys"
COMMON = "tier prompt_tokens invalid overflow cached_tokens rendered_input_hash"
POINT = COMMON + " task_id candidate_id prob_true protocol"
STRUCTURE = COMMON + " structure structure_template_hash task_id"
GROUP = (
    STRUCTURE
    + " base_protocol group_key member_item_ids group_size bucket_id requested_k option_keys p_group_positive choice_probs"
)
ENTITY = STRUCTURE + " entity_key probs"


def load_custom_bundle(
    candidates_df,
    s0_df=None,
    groups_df=None,
    entities_df=None,
    *,
    rates=None,
    snapshot=None,
    split="test",
    tiers=None,
    feature_columns=(),
    feature_costs=(),
    calibration=(),
    bucket_specs=(),
):
    """rates[tier] in card-s/M tokens. Explicit feature_columns only."""
    rows = records(candidates_df)
    items = project(rows, ITEM)
    if any(
        re.search("truth|label|target|verdict|^y$|witness|prob", k, re.IGNORECASE)
        for k in feature_columns
    ):
        raise ValueError("forbidden online feature")
    for r, item in zip(rows, items, strict=True):
        item["features"] = {k: r[k] for k in feature_columns}
    if snapshot is not None:
        if any(source is not None for source in (s0_df, groups_df, entities_df, rates)):
            raise ValueError("snapshot already contains observations and rates")
        frozen = Snapshot(snapshot)
        if frozen.meta["source"] != "custom":
            raise ValueError("expected a custom snapshot")
        (task,) = frozen.meta["files"]
        by_id = {str(item["candidate_id"]): item for item in items}
        if len(by_id) != len(items):
            raise ValueError("duplicate candidate")
        bundle = frozen.bundle(
            task,
            split,
            tiers,
            items=by_id,
            calibration=calibration,
            bucket_specs=bucket_specs,
            provenance=(("task", task), ("split", split)),
        )
        if feature_costs:
            raw_fc = feature_costs.items() if hasattr(feature_costs, "items") else feature_costs
            norm_fc = tuple((str(k), float(v)) for k, v in raw_fc)
            if any(not k or not isfinite(v) or v < 0 for k, v in norm_fc):
                raise ValueError("invalid feature_costs")
            bundle = replace(bundle, feature_costs=norm_fc)
        return bundle, truth_for(rows)
    if s0_df is None or rates is None:
        raise ValueError("provide s0_df and rates or a snapshot")
    bundle = build_bundle(
        items,
        project(records(s0_df), POINT),
        project(records(groups_df), GROUP),
        project(records(entities_df), ENTITY),
        rates=rates,
        calibration=calibration,
        bucket_specs=bucket_specs,
        feature_costs=feature_costs,
    )
    return bundle, truth_for(rows)


TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
ROOT = Path(__file__).resolve().parents[1] / "runs"


def manifest(e16, e17, task, split):
    path = e16 / "sample_manifest/items" / f"{task}.parquet"
    filters = [("split", "=", split)]
    if task == "biodex_reaction":
        # E16 scored only the nested prefix of 250 documents (including the first 100).
        filters.append(("nested_slice", "in", ["100", "250"]))
    if task in ("semceb_Q063", "semceb_Q064"):
        path = e17 / "sample_manifest/items" / f"{task}__S4_score_1d.parquet"
    return pq.read_table(
        path, columns=["candidate_id", "group_id", "label"], filters=filters
    ).to_pylist()


def frozen_s0(e16, e17, task, tier):
    local = manifest(e16, e17, task, "cal")
    tasks = (
        [task]
        if any(r["label"] is not None for r in local)
        else sorted(p.stem for p in (e16 / "sample_manifest/items").glob("semceb_Q*.parquet"))
    )
    samples = []
    for q in tasks:
        ys = {
            r["candidate_id"]: r["label"]
            for r in manifest(e16, e17, q, "cal")
            if r["label"] is not None
        }
        if not ys:
            continue
        for r in records(e16 / "predictions" / tier / f"{q}.jsonl"):
            cid = r["candidate_id"]
            if cid in ys and not r["invalid"]:
                samples.append((r["prob_true"], ys[cid]))
    return ("S0", tier, "", *fit_platt(samples))


def group_rows(e17, path, task, tier, kind, split, calibrate):
    """Check against the independently frozen membership and order, including partial tails."""
    rows = records(path)
    active = [r for r in rows if r["split"] == split]
    expected = pq.read_table(
        e17 / "sample_manifest/groups" / path.with_suffix(".parquet").name,
        columns=["group_key", "member_candidate_ids", "bucket_id", "requested_k"],
        filters=[("split", "=", split)],
    ).to_pylist()
    manifest = {r["group_key"]: r for r in expected}
    if len(active) != len(expected):
        raise ValueError(f"incomplete groups {path}")
    for r in active:
        g = manifest[r["group_key"]]
        if (
            r["member_item_ids"] != g["member_candidate_ids"]
            or r["bucket_id"] != g["bucket_id"]
            or r["requested_k"] != g["requested_k"]
            or r["structure"] != kind
            or r["tier"] != tier
        ):
            raise ValueError(f"misaligned group {r['group_key']}")
    priors = []
    if calibrate and kind.startswith("S1") and active:
        training = [r for r in rows if r["split"] == "cal"]
        if not training and task.startswith("semceb_"):
            training = [
                r
                for f in sorted(path.parent.glob(f"semceb_Q*__k{active[0]['requested_k']}.jsonl"))
                for r in records(f)
                if r["split"] == "cal"
            ]
        priors = group_priors(active, training, tier)
    return project(active, GROUP), priors


def group_priors(active, training, tier):
    priors = []
    for bucket in sorted({r["bucket_id"] for r in active}):
        sample = [r for r in training if r["bucket_id"] == bucket] or training
        pairs = [
            (r["p_group_positive"], r["group_label"])
            for r in sample
            if r["p_group_positive"] is not None
            and r["group_label"] is not None
            and not r["invalid"]
            and not r["overflow"]
        ]
        if pairs:
            priors.append(("S1", tier, f"{active[0]['requested_k']}:{bucket}", *fit_platt(pairs)))
    return priors


def _attach_feature_costs(bundle, feature_costs):
    if not feature_costs:
        return bundle
    raw_fc = feature_costs.items() if hasattr(feature_costs, "items") else feature_costs
    norm_fc = tuple((str(k), float(v)) for k, v in raw_fc)
    if any(not k or not isfinite(v) or v < 0 for k, v in norm_fc):
        raise ValueError("invalid feature_costs")
    return replace(bundle, feature_costs=norm_fc)


def load_e16_e17_bundle(
    task_id,
    split="test",
    *,
    root=ROOT,
    tiers=TIERS,
    calibrate=True,
    snapshot=None,
    feature_costs=(),
):
    """Load a development task. S4 self-joins use their internal disjoint manifest."""
    if split not in ("cal", "test") or not re.fullmatch(r"[a-z0-9_]+|semceb_Q\d{3}", task_id):
        raise ValueError("expected a development task and split")
    if not set(tiers) <= set(TIERS):
        raise ValueError("unknown tier")
    root = Path(root)
    e16 = root / "e16-bucket-criteria/active_e02_semceb"
    e17 = root / "e17-operator-structure"
    if task_id not in {
        t["id"] for t in json.loads((e16 / "sample_manifest/tasks.json").read_text())
    }:
        raise ValueError("task outside development manifest")
    protocol = json.loads((e17 / "protocol.json").read_text())
    rows = manifest(e16, e17, task_id, split)
    if not rows:
        raise ValueError(f"no records for {task_id}/{split}")
    items = {str(r["candidate_id"]): {"candidate_id": str(r["candidate_id"])} for r in rows}
    features = [
        "bm25",
        "tfidf_cos",
        "keyword_overlap",
        "constraint_cnt",
        "total_char_len",
        "bge_m3_cos",
    ]
    for r in pq.read_table(
        e16 / "features" / f"{task_id}.parquet", columns=["candidate_id", *features]
    ).to_pylist():
        if r["candidate_id"] in items:
            items[r["candidate_id"]]["features"] = {k: r[k] for k in features if r[k] is not None}
    rates = read_rates(e16 / "cost_ledger.jsonl", "task_segment")
    bucket_specs = []
    bdefs_path = e16 / "bucket_definitions.json"
    if bdefs_path.exists():
        for name, spec in json.loads(bdefs_path.read_text()).get(task_id, {}).items():
            m = re.search(r"__k(\d+)$", name)
            if spec.get("kind") == "1d" and m and spec.get("feat_name") in features:
                bucket_specs.append(
                    (
                        str(spec["feat_name"]),
                        spec.get("variant") == "zero_bucket_then_quantile",
                        int(m.group(1)),
                        bool(spec.get("has_zero_bucket")),
                        tuple(map(float, spec["edges"])),
                    )
                )
    meta = (
        ("task", task_id),
        ("split", split),
        ("config_sha256", protocol["config_sha256"]),
        ("protocol", protocol["base_protocol"]),
        ("templates", protocol["structure_version"]),
    )
    if snapshot is not None:
        from system.layer2.acquisition.development import source_digest

        from .acquired import calibration_for

        frozen = Snapshot(snapshot)
        if frozen.meta["source"] != "e16_e17_development" or frozen.meta[
            "inventory"
        ] != source_digest(root):
            raise ValueError("snapshot does not match development files")
        calibration = calibration_for(frozen, e16, e17, task_id, tiers, split) if calibrate else ()
        return _attach_feature_costs(
            frozen.bundle(
                task_id,
                split,
                tiers,
                items=items,
                calibration=calibration,
                bucket_specs=bucket_specs,
                provenance=meta,
                rates={t: rates[t] for t in tiers},
            ),
            feature_costs,
        ), truth_for(rows)
    segments = read_rates(e17 / "cost_ledger.jsonl", "structure_segment")
    s0, groups, entities, calibration = [], [], [], []
    for tier in tiers:
        raw = records(e16 / "predictions" / tier / f"{task_id}.jsonl")
        point = [r for r in raw if r["candidate_id"] in items]
        if {r["candidate_id"] for r in point} != items.keys() or any(
            r["tier"] != tier for r in point
        ):
            raise ValueError("S0 alignment")
        s0.extend(project(point, POINT))
        if calibrate:
            calibration.append(frozen_s0(e16, e17, task_id, tier))
        p = e17 / "predictions" / tier
        for kind in ("S1_group_existence", "S2_count_witness"):
            for path in sorted((p / kind).glob(f"{task_id}__k*.jsonl")):
                projected, priors = group_rows(e17, path, task_id, tier, kind, split, calibrate)
                groups.extend(projected)
                calibration.extend(priors)
        path = p / "S4_score_1d" / f"{task_id}.jsonl"
        if path.exists():
            needed = set()
            pairs = records(path)
            if calibrate:
                train = [
                    (r["score_level"], r["label"])
                    for r in pairs
                    if r["split"] == "cal"
                    and r["label"] is not None
                    and not r["invalid"]
                    and not r["overflow"]
                ]
                if train:
                    calibration.append(("S4", tier, "", *fit_platt(train)))
            for pair in pairs:
                if pair["split"] != split:
                    continue
                if (
                    pair["structure_template_hash"]
                    != protocol["structure_template_hashes"]["S4_score_1d"]
                    or pair["tier"] != tier
                    or pair["task_id"] != task_id
                ):
                    raise ValueError("S4 protocol mismatch")
                cid = pair["candidate_id"]
                keys = pair["entity_keys"]
                if items[cid].setdefault("entity_keys", keys) != keys:
                    raise ValueError("entity alignment")
                needed.update(keys)
            atoms = project(
                (
                    r
                    for r in records(path.parent / "entities" / path.name)
                    if r["entity_key"] in needed
                ),
                ENTITY,
            )
            if {a["entity_key"] for a in atoms} != needed:
                raise ValueError("missing entity")
            for a in atoms:
                a.update(tier=tier, structure="S4_score_1d", task_id=task_id)
            entities.extend(atoms)
    if any(r["task_id"] != task_id for r in s0 + groups):
        raise ValueError("task mismatch")
    return _attach_feature_costs(
        frozen_bundle(
            list(items.values()),
            s0,
            groups,
            entities,
            protocol=protocol,
            rates={t: rates[t] for t in tiers},
            segments=segments,
            calibration=calibration,
            provenance=meta,
            bucket_specs=bucket_specs,
        ),
        feature_costs,
    ), truth_for(rows)


def load_pair_map(bundle, *, root=ROOT):
    """Project public self-join endpoints, including S4's internal split by ID."""
    task = dict(bundle.provenance).get("task", "")
    base = Path(root) / "e16-bucket-criteria/active_e02_semceb/sample_manifest"
    if not re.fullmatch(r"semceb_Q\d{3}", task) or task not in {
        t["id"] for t in json.loads((base / "tasks.json").read_text())
    }:
        raise ValueError("expected a SemCEB development manifest")
    ids = {c.candidate_id for c in bundle.candidates}
    rows = pq.read_table(
        base / "items" / f"{task}.parquet",
        columns=["candidate_id", "left_doc_id", "right_doc_id"],
    ).to_pylist()
    pairs = {}
    for row in rows:
        cid = str(row["candidate_id"])
        if cid not in ids:
            continue
        endpoints = row["left_doc_id"], row["right_doc_id"]
        if cid in pairs or None in endpoints:
            raise ValueError(f"invalid pair for {cid}")
        pairs[cid] = tuple(map(str, endpoints))
    if not pairs or pairs.keys() != ids:
        raise ValueError("incomplete join endpoints")
    return pairs
