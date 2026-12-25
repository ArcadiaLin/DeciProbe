"""Frozen action schema and measured segment rates."""

import json
from collections import defaultdict

from .schema import build_bundle


def read_rates(ledger, event):
    sums = defaultdict(lambda: [0.0, 0])
    with ledger.open() as stream:
        for line in stream:
            row = json.loads(line)
            if (
                row["event_type"] != event
                or not row.get("items_written")
                or row.get("input_tokens", 0) <= 0
            ):
                continue
            tier = row["tier"]
            keys = [tier]
            if event == "structure_segment":
                keys.append((tier, row["structure"], row["task_id"], int(row.get("k") or 0)))
            for key in keys:
                sums[key][0] += row["gpu_card_sec"]
                sums[key][1] += row["input_tokens"]
    return {key: sec * 1e6 / tok for key, (sec, tok) in sums.items()}


def frozen_bundle(
    items,
    s0,
    groups,
    entities,
    *,
    protocol,
    rates,
    segments,
    calibration,
    provenance,
    bucket_specs=(),
):
    if (
        protocol["base_protocol"] != "D2_famB_g5"
        or protocol["structure_version"] != "e17_structures_v3"
    ):
        raise ValueError("incompatible E17 protocol")
    for row in s0:
        if row["protocol"] != protocol["base_protocol"] or row["cached_tokens"]:
            raise ValueError("S0 protocol mismatch")
        row["rate_source"] = "E16:tier"
    for row in groups + entities:
        structure = row["structure"]
        key = (row["tier"], structure, row["task_id"], int(row.get("requested_k", 0)))
        if (
            row["structure_template_hash"] != protocol["structure_template_hashes"][structure]
            or row["cached_tokens"]
        ):
            raise ValueError(f"changed template/cache {key}")
        if structure.startswith(("S1", "S2")):
            m = len(row["member_item_ids"])
            opts = (
                ["false", "true"]
                if structure.startswith("S1")
                else ["none", *(f"only_{j + 1}" for j in range(m)), "multi"]
            )
            if (
                row["base_protocol"] != protocol["base_protocol"]
                or m != row["group_size"]
                or row["option_keys"] != (opts if m > 1 else [])
            ):
                raise ValueError(f"group protocol mismatch {key}")
        row["rate"] = segments[key] if key in segments else segments[row["tier"]]
        row["rate_source"] = "E17:segment" if key in segments else "E17:tier_fallback"
    return build_bundle(
        items,
        s0,
        groups,
        entities,
        rates=rates,
        calibration=calibration,
        provenance=provenance,
        bucket_specs=bucket_specs,
    )
