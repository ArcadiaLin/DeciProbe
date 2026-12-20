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
from .workload import (
    ContextAdmissionRule,
    action_inventory_hash,
    check_bundle_context_clean,
    filter_bundle_tables_by_context,
)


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
    context_rule: ContextAdmissionRule | None = None,
    context_op: str | None = None,
    context_task_id: str | None = None,
    context_unit_key: str | None = None,
    token_counter=None,
    require_clean_context: bool = False,
):
    """rates[tier] in card-s/M tokens. Explicit feature_columns only."""
    rows = records(candidates_df)
    s0_rows = None if s0_df is None else records(s0_df)
    group_rows_in = None if groups_df is None else records(groups_df)
    if context_rule is not None:
        if snapshot is not None:
            raise ValueError("apply context_rule before freezing a snapshot; use require_clean_context to audit snapshots")
        rows, s0_rows, group_rows_in, _ = filter_bundle_tables_by_context(
            rows,
            s0_rows,
            group_rows_in,
            op=context_op,
            task_id=context_task_id,
            rule=context_rule,
            token_counter=token_counter,
            unit_key=context_unit_key,
        )
    items = project(rows, ITEM)
    if any(
        re.search("truth|label|target|verdict|^y$|witness|prob", k, re.IGNORECASE)
        for k in feature_columns
    ):
        raise ValueError("forbidden online feature")
    for r, item in zip(rows, items, strict=True):
        item["features"] = {k: r[k] for k in feature_columns}
    ctx_limit = context_rule.context_limit if context_rule is not None else 32768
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
        if require_clean_context:
            bundle = replace(bundle, provenance=(*bundle.provenance, ("action_inventory", action_inventory_hash(bundle.actions))))
            rep = check_bundle_context_clean(bundle, context_limit=ctx_limit)
            if not rep["clean"]:
                raise ValueError(f"bundle fails clean-context check: {rep}")
        return bundle, truth_for(rows)
    if s0_rows is None or rates is None:
        raise ValueError("provide s0_df and rates or a snapshot")
    bundle = build_bundle(
        items,
        project(s0_rows, POINT),
        project(group_rows_in or (), GROUP),
        project(records(entities_df), ENTITY),
        rates=rates,
        calibration=calibration,
        bucket_specs=bucket_specs,
        feature_costs=feature_costs,
    )
    if require_clean_context or context_rule is not None:
        bundle = replace(bundle, provenance=(*bundle.provenance, ("action_inventory", action_inventory_hash(bundle.actions))))
    if require_clean_context:
        rep = check_bundle_context_clean(bundle, context_limit=ctx_limit)
        if not rep["clean"]:
            raise ValueError(f"bundle fails clean-context check: {rep}")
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


EXT8_HUMAN_GOLD = frozenset(
    {
        "biodex_reaction",
        "esci_exact",
        "fever_supports",
        "fever_refutes",
        "movie_negative",
        "movie_positive",
        "enron_entity",
        "enron_pipeline",
    }
)


def reprice_bundle_settlement(
    bundle,
    *,
    cost_mode: str = "hardware_surface",
    surface=None,
    e16_rates: Mapping[str, float] | None = None,
    wave_size: int = 32,
):
    """Return a copy of `bundle` whose `ActionSpec.cost` reflects the chosen settlement basis."""
    if cost_mode == "snapshot_segment":
        return bundle
    if cost_mode == "hardware_surface":
        from system.hardware_cost import HardwareCostSurface

        surf = surface if surface is not None else HardwareCostSurface.load()
        src_tag = f"hw_surface_w{int(wave_size)}:{surf.version[:12]}"
        obs_by_k = {o.key: o for o in bundle.observations}
        re_actions = []
        for a in bundle.actions:
            singleton = a.kind in ("S1", "S2") and len(a.members) == 1
            o = obs_by_k[a.key]
            new_c = (
                0.0
                if (singleton or o.overflow or a.tokens <= 0)
                else surf.call_cost(a.tier, a.kind, a.tokens, wave_size=wave_size)
            )
            re_actions.append(replace(a, cost=float(new_c), rate_source=src_tag))
        return replace(
            bundle,
            actions=tuple(re_actions),
            provenance=tuple(bundle.provenance) + (("settlement_basis", src_tag),),
        )
    if cost_mode == "e16_linear":
        rates_map = dict(e16_rates) if e16_rates is not None else dict(bundle.rates)
        obs_by_k = {o.key: o for o in bundle.observations}
        re_actions = []
        for a in bundle.actions:
            singleton = a.kind in ("S1", "S2") and len(a.members) == 1
            o = obs_by_k[a.key]
            new_c = (
                0.0
                if (singleton or o.overflow or a.tokens <= 0)
                else float(a.tokens) * float(rates_map[a.tier]) / 1e6
            )
            re_actions.append(replace(a, cost=float(new_c), rate_source="e16_linear:tier"))
        return replace(
            bundle,
            actions=tuple(re_actions),
            provenance=tuple(bundle.provenance) + (("settlement_basis", "e16_linear:tier"),),
        )
    raise ValueError(f"unknown cost_mode {cost_mode!r}")


def load_external_natural_bundle(
    task_id: str,
    split: str = "test",
    *,
    root=ROOT,
    tiers=TIERS,
    snapshot=None,
    cost_mode: str = "hardware_surface",
    surface=None,
    wave_size: int = 32,
    feature_costs=(),
    calibrate: bool = True,
    raw_s1: bool = True,
    include_groups: bool = True,
):
    """Load an external human-gold task from `external-natural-v1` (test) or `development-v1` (cal).

    Strictly rejects SemCEB LLM-reference tasks, preserves S0 in-task `cal` Platt scaling,
    defaults S1 to raw probability (`raw_s1=True`), and prices settlement via `cost_mode`.
    """
    if task_id.startswith("semceb_") or task_id not in EXT8_HUMAN_GOLD:
        raise ValueError(f"expected external human-gold task in EXT8, got {task_id!r}")
    if split not in ("cal", "test"):
        raise ValueError(f"expected split in ('cal', 'test'), got {split!r}")
    if not set(tiers) <= set(TIERS):
        raise ValueError("unknown tier")

    root = Path(root)
    e16 = root / "e16-bucket-criteria/active_e02_semceb"
    e17 = root / "e17-operator-structure"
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

    e16_rates = read_rates(e16 / "cost_ledger.jsonl", "task_segment")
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

    snap_path = (
        Path(snapshot)
        if snapshot is not None
        else (root / "acquisition" / ("external-natural-v1" if split == "test" else "development-v1"))
    )
    frozen = Snapshot(snap_path)
    allowed_sources = {"external_natural_full_v1", "e16_e17_development"}
    if frozen.meta.get("source") not in allowed_sources:
        raise ValueError(f"unexpected snapshot source {frozen.meta.get('source')!r}")

    if calibrate:
        if raw_s1:
            calibration = tuple(frozen_s0(e16, e17, task_id, tier) for tier in tiers)
        else:
            from .acquired import calibration_for

            calibration = tuple(calibration_for(frozen, e16, e17, task_id, tiers, split))
    else:
        calibration = ()

    meta = (
        ("task", task_id),
        ("split", split),
        ("config_sha256", protocol["config_sha256"]),
        ("protocol", protocol["base_protocol"]),
        ("templates", protocol["structure_version"]),
    )
    if not include_groups:
        tier_set = set(tiers)
        points = []
        domain = {k: dict(v) for k, v in items.items()}
        for row in frozen.rows(task_id, tiers):
            if row["structure"] == "S0" and row["candidate_id"] in domain:
                row["rendered_input_hash"] = row["fingerprint"]
                domain[row["candidate_id"]]["entity_keys"] = row["entity_keys"]
                points.append(row)
        if {(r["tier"], r["candidate_id"]) for r in points} != {
            (t, c) for t in tier_set for c in domain
        }:
            raise ValueError("incomplete S0 snapshot domain")
        raw_bundle = build_bundle(
            list(domain.values()),
            points,
            (),
            (),
            rates={t: e16_rates[t] for t in tiers},
            provenance=meta
            + (("snapshot", frozen.version), ("executor", frozen.meta["executor"])),
            calibration=calibration,
            bucket_specs=bucket_specs,
        )
    else:
        raw_bundle = frozen.bundle(
            task_id,
            split,
            tiers,
            items=items,
            calibration=calibration,
            bucket_specs=bucket_specs,
            provenance=meta,
            rates={t: e16_rates[t] for t in tiers},
        )
    priced = reprice_bundle_settlement(
        raw_bundle,
        cost_mode=cost_mode,
        surface=surface,
        e16_rates=e16_rates,
        wave_size=wave_size,
    )
    return _attach_feature_costs(priced, feature_costs), truth_for(rows)


CONTROLLED_REGIME_SPEC: dict[int, dict[str, dict[str, int]]] = {
    4: {
        "R1_empty_dom": {"pos0": 80, "pos1": 15, "pos2": 4, "pos3plus": 1},
        "R2_single_heavy": {"pos0": 50, "pos1": 45, "pos2": 4, "pos3plus": 1},
        "R3_multi_heavy": {"pos0": 20, "pos1": 20, "pos2": 40, "pos3plus": 20},
        "R4a_dispersed": {"pos0": 80, "pos1": 20, "pos2": 0, "pos3plus": 0},
        "R4b_clustered": {"pos0": 90, "pos1": 0, "pos2": 10, "pos3plus": 0},
    },
    8: {
        "R1_empty_dom": {"pos0": 40, "pos1": 8, "pos2": 1, "pos3plus": 1},
        "R2_single_heavy": {"pos0": 25, "pos1": 22, "pos2": 2, "pos3plus": 1},
        "R3_multi_heavy": {"pos0": 10, "pos1": 10, "pos2": 20, "pos3plus": 10},
        "R4a_dispersed": {"pos0": 40, "pos1": 10, "pos2": 0, "pos3plus": 0},
        "R4b_clustered": {"pos0": 45, "pos1": 0, "pos2": 5, "pos3plus": 0},
    },
}


def _build_constructed_workload_bundle(
    *,
    task_id: str,
    member_tuples_by_k: Mapping[int, list[tuple[str, ...]]],
    snapshot_path: Path,
    expected_source: str,
    shuffle_tag: str,
    root: Path = ROOT,
    tiers: tuple[str, ...] = TIERS,
    cost_mode: str = "hardware_surface",
    surface=None,
    wave_size: int = 32,
    feature_costs=(),
    raw_s1: bool = True,
    provenance_extra: tuple[tuple[str, str], ...] = (),
):
    """Build a leak-free constructed `ReplayBundle` with anonymized buckets & shuffled order."""
    import hashlib

    if task_id.startswith("semceb_") or task_id not in EXT8_HUMAN_GOLD:
        raise ValueError(f"expected external human-gold task in EXT8, got {task_id!r}")
    if not set(tiers) <= set(TIERS):
        raise ValueError("unknown tier")

    root = Path(root)
    e16 = root / "e16-bucket-criteria/active_e02_semceb"
    e17 = root / "e17-operator-structure"
    test_rows = {str(r["candidate_id"]): r for r in manifest(e16, e17, task_id, "test")}

    # Shuffle group order deterministically by member-tuple hash (never by stratum or label!)
    ordered_by_k: dict[int, list[tuple[str, ...]]] = {}
    all_cids_set: set[str] = set()
    for k_val, m_list in sorted(member_tuples_by_k.items()):
        shuf = sorted(
            m_list,
            key=lambda mems: hashlib.sha256(
                f"{shuffle_tag}|k={k_val}|{'|'.join(mems)}".encode()
            ).digest(),
        )
        cids_k = [cid for mems in shuf for cid in mems]
        if len(set(cids_k)) != len(cids_k):
            raise ValueError(f"duplicate candidate inside constructed k={k_val} workload")
        if not all_cids_set:
            all_cids_set = set(cids_k)
        elif set(cids_k) != all_cids_set:
            raise ValueError("k slices in constructed workload do not cover identical candidates")
        ordered_by_k[int(k_val)] = shuf

    ordered_cids = sorted(
        all_cids_set,
        key=lambda cid: hashlib.sha256(f"{shuffle_tag}|cid|{cid}".encode()).digest(),
    )
    workload_rows = [test_rows[cid] for cid in ordered_cids]
    items = {cid: {"candidate_id": cid} for cid in ordered_cids}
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
        cid = str(r["candidate_id"])
        if cid in items:
            items[cid]["features"] = {k: r[k] for k in features if r[k] is not None}

    e16_rates = read_rates(e16 / "cost_ledger.jsonl", "task_segment")
    frozen = Snapshot(snapshot_path)
    if frozen.meta.get("source") != expected_source:
        raise ValueError(
            f"unexpected snapshot source {frozen.meta.get('source')!r} != {expected_source!r}"
        )

    wanted_groups = {(k_val, mems) for k_val, m_list in ordered_by_k.items() for mems in m_list}
    points = []
    grp_lookup: dict[tuple[str, str, int, tuple[str, ...]], dict] = {}
    tier_set = set(tiers)
    for row in frozen.rows(task_id, tiers):
        if row.get("split") != "test":
            continue
        st = row["structure"]
        tr = row["tier"]
        if tr not in tier_set:
            continue
        if st == "S0":
            cid = str(row["candidate_id"])
            if cid in items:
                r_copy = dict(row)
                r_copy["rendered_input_hash"] = row["fingerprint"]
                items[cid]["entity_keys"] = row.get("entity_keys", ())
                points.append(r_copy)
        elif st in ("S1", "S2"):
            rk = int(row["requested_k"])
            mems = tuple(str(x) for x in row["member_item_ids"])
            if (rk, mems) in wanted_groups:
                r_copy = dict(row)
                r_copy["rendered_input_hash"] = row["fingerprint"]
                # Strip all stratum / selectivity tags from online-visible bucket_id!
                r_copy["bucket_id"] = "constructed_b0"
                grp_lookup[tr, st, rk, mems] = r_copy

    groups = []
    for tr in tiers:
        for st in ("S1", "S2"):
            for k_val, m_list in sorted(ordered_by_k.items()):
                for mems in m_list:
                    g_row = grp_lookup.get((tr, st, k_val, mems))
                    if g_row is None:
                        raise ValueError(
                            f"missing {st} group in {snapshot_path} for {task_id}/{tr}/k={k_val}"
                        )
                    groups.append(g_row)

    calibration = tuple(frozen_s0(e16, e17, task_id, tier) for tier in tiers) if raw_s1 else ()
    raw_bundle = build_bundle(
        [items[cid] for cid in ordered_cids],
        points,
        groups,
        (),
        rates={t: e16_rates[t] for t in tiers},
        calibration=calibration,
        provenance=(
            ("task", task_id),
            ("split", "constructed_test"),
            ("snapshot", frozen.version),
            *provenance_extra,
        ),
    )
    priced = reprice_bundle_settlement(
        raw_bundle,
        cost_mode=cost_mode,
        surface=surface,
        e16_rates=e16_rates,
        wave_size=wave_size,
    )
    return _attach_feature_costs(priced, feature_costs), truth_for(workload_rows)


def load_controlled_sparse_bundle(
    task_id: str,
    k: int,
    regime: str,
    *,
    root=ROOT,
    tiers=TIERS,
    snapshot=None,
    manifest_csv=None,
    cost_mode: str = "hardware_surface",
    surface=None,
    wave_size: int = 32,
    shuffle_seed: int = 20261215,
):
    """Load an anonymized `controlled-sparse-v1` workload (`R1..R4b`, `N=400`)."""
    import csv

    k_int = int(k)
    if k_int not in CONTROLLED_REGIME_SPEC or regime not in CONTROLLED_REGIME_SPEC[k_int]:
        raise ValueError(f"unknown controlled sparse (k={k!r}, regime={regime!r})")
    root_p = Path(root)
    snap_p = Path(snapshot) if snapshot is not None else (root_p / "acquisition/controlled-sparse-v1")
    man_p = (
        Path(manifest_csv)
        if manifest_csv is not None
        else (root_p / "main2/external-gold/s23_controlled_groups_manifest.csv")
    )
    by_stratum: dict[str, list[tuple[str, ...]]] = {}
    with man_p.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["task"] == task_id and int(row["k"]) == k_int:
                by_stratum.setdefault(row["stratum"], []).append(
                    tuple(str(row["member_ids"]).split("|"))
                )
    selected: list[tuple[str, ...]] = []
    for stratum, cnt in CONTROLLED_REGIME_SPEC[k_int][regime].items():
        if cnt <= 0:
            continue
        avail = by_stratum.get(stratum, [])
        if len(avail) < cnt:
            raise ValueError(f"insufficient {stratum} groups for {task_id} k={k_int} {regime}")
        selected.extend(avail[:cnt])
    return _build_constructed_workload_bundle(
        task_id=task_id,
        member_tuples_by_k={k_int: selected},
        snapshot_path=snap_p,
        expected_source="controlled_sparse_manifest_v1",
        shuffle_tag=f"ctrl_sparse|{shuffle_seed}|{task_id}|{k_int}",
        root=root_p,
        tiers=tiers,
        cost_mode=cost_mode,
        surface=surface,
        wave_size=wave_size,
        provenance_extra=(("workload_family", "controlled_sparse_v1"),),
    )


def load_selectivity_sweep_bundle(
    task_id: str,
    target_selectivity: float,
    sweep_seed: int,
    *,
    root=ROOT,
    tiers=TIERS,
    snapshot=None,
    manifest_csv=None,
    cost_mode: str = "hardware_surface",
    surface=None,
    wave_size: int = 32,
):
    """Load an anonymized `selectivity-sweep-v1` workload (`N=400`, both `k=4` and `k=8`)."""
    import csv

    root_p = Path(root)
    snap_p = Path(snapshot) if snapshot is not None else (root_p / "acquisition/selectivity-sweep-v1")
    man_p = (
        Path(manifest_csv)
        if manifest_csv is not None
        else (root_p / "main2/selectivity-sweep/workloads_manifest.csv")
    )
    by_k: dict[int, list[tuple[str, ...]]] = {}
    with man_p.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (
                row["task"] == task_id
                and int(row["seed"]) == int(sweep_seed)
                and abs(float(row["target_selectivity"]) - float(target_selectivity)) <= 1e-9
            ):
                by_k.setdefault(int(row["k"]), []).append(tuple(str(row["member_ids"]).split("|")))
    if not by_k:
        raise ValueError(
            f"no selectivity-sweep workload found for {task_id} sel={target_selectivity} seed={sweep_seed}"
        )
    return _build_constructed_workload_bundle(
        task_id=task_id,
        member_tuples_by_k=by_k,
        snapshot_path=snap_p,
        expected_source="selectivity_sweep_v1",
        shuffle_tag=f"sel_sweep|{sweep_seed}|{task_id}",
        root=root_p,
        tiers=tiers,
        cost_mode=cost_mode,
        surface=surface,
        wave_size=wave_size,
        provenance_extra=(("workload_family", "selectivity_sweep_v1"),),
    )
