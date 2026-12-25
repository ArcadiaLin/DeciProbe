"""I/O boundary. Only allowlisted data crosses into system. Never pass raw rows to a policy."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite, isnan
from pathlib import Path

import pyarrow.parquet as pq

from system.dm.acquisition.snapshot import Snapshot
from system.dm.backends.loaders.schema import build_bundle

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
            raise ValueError(
                "apply context_rule before freezing a snapshot; use require_clean_context to audit snapshots"
            )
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
            bundle = replace(
                bundle,
                provenance=(
                    *bundle.provenance,
                    ("action_inventory", action_inventory_hash(bundle.actions)),
                ),
            )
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
        bundle = replace(
            bundle,
            provenance=(
                *bundle.provenance,
                ("action_inventory", action_inventory_hash(bundle.actions)),
            ),
        )
    if require_clean_context:
        rep = check_bundle_context_clean(bundle, context_limit=ctx_limit)
        if not rep["clean"]:
            raise ValueError(f"bundle fails clean-context check: {rep}")
    return bundle, truth_for(rows)


def _attach_feature_costs(bundle, feature_costs):
    if not feature_costs:
        return bundle
    raw_fc = feature_costs.items() if hasattr(feature_costs, "items") else feature_costs
    norm_fc = tuple((str(k), float(v)) for k, v in raw_fc)
    if any(not k or not isfinite(v) or v < 0 for k, v in norm_fc):
        raise ValueError("invalid feature_costs")
    return replace(bundle, feature_costs=norm_fc)
