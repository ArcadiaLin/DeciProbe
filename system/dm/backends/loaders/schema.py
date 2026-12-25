"""Normalize projected, query-local records. No experiment-specific paths."""

import json
from collections import defaultdict
from math import isclose, isfinite

from system.dm.records import ActionSpec, Candidate, Observation, ReplayBundle


def build_bundle(
    candidates,
    s0,
    groups=(),
    entities=(),
    *,
    rates,
    calibration=(),
    provenance=(),
    bucket_specs=(),
    feature_costs=(),
):
    items = []
    for r in candidates:
        prior = r.get("prior")
        if prior is not None and not 0 <= prior <= 1:
            raise ValueError("bad prior")
        items.append(
            Candidate(
                str(r["candidate_id"]),
                prior,
                tuple(sorted((k, float(v)) for k, v in r.get("features", {}).items())),
                str(r.get("text", "")),
                tuple(map(str, r.get("entity_keys", ()))),
            )
        )
    ids = {i.candidate_id for i in items}
    if not ids or len(ids) != len(items):
        raise ValueError("missing or duplicate candidates")
    specs = []
    results = []
    seen = set()
    points = set()

    def add(row, kind, members, identity, *, k=0):
        tier = str(row["tier"])
        key = json.dumps([tier, kind, k, identity], ensure_ascii=False, separators=(",", ":"))
        if (
            key in seen
            or not members
            or len(set(members)) != len(members)
            or any(x not in ids for x in members)
        ):
            raise ValueError(f"duplicate action or invalid membership {key}")
        seen.add(key)
        overflow = bool(row.get("overflow", False))
        invalid = overflow or bool(row.get("invalid", False))
        tokens = int(row["prompt_tokens"])
        if tokens < 0 or tokens != row["prompt_tokens"]:
            raise ValueError("invalid token count")
        rate = row.get("rate", rates.get((tier, kind, k), rates.get(tier)))
        if rate is None or not isfinite(rate) or rate < 0:
            raise ValueError(f"missing/invalid rate {key}")
        singleton = kind in ("S1", "S2") and len(members) == 1
        cost = 0.0 if singleton or overflow else tokens * rate / 1e6
        if invalid or singleton:
            probs = ()
        elif kind in ("S0", "S1"):
            p = float(row["prob_true" if kind == "S0" else "p_group_positive"])
            probs = (1 - p, p)
        else:
            probs = tuple(map(float, row["choice_probs" if kind == "S2" else "probs"]))
            if len(probs) != (len(members) + 2 if kind == "S2" else 5):
                raise ValueError(f"wrong distribution size {key}")
        if probs and (
            any(not 0 <= v <= 1 for v in probs) or not isclose(sum(probs), 1, abs_tol=1e-6)
        ):
            raise ValueError(f"invalid distribution {key}")
        specs.append(
            ActionSpec(
                key,
                kind,
                tier,
                members,
                tokens,
                cost,
                identity if kind in ("S1", "S2") else "",
                k,
                str(row.get("bucket_id", "")),
                identity if kind == "S4" else "",
                str(row.get("rendered_input_hash") or ""),
                row.get("rate_source", "custom"),
            )
        )
        results.append(Observation(key, probs, invalid, overflow))

    for row in s0:
        cid = str(row["candidate_id"])
        points.add((str(row["tier"]), cid))
        add(row, "S0", (cid,), cid)
    if {x for _, x in points} != ids:
        raise ValueError("each candidate needs S0 coverage")
    membership = {}
    for row in groups:
        kind = row["structure"].split("_")[0]
        if kind not in ("S1", "S2"):
            raise ValueError("unsupported structure")
        members = tuple(map(str, row["member_item_ids"]))
        k = int(row.get("requested_k", len(members)))
        gid = str(row["group_key"])
        if k < len(members) or membership.setdefault((gid, k), members) != members:
            raise ValueError(f"changed frozen group {gid}")
        if any((row["tier"], x) not in points for x in members):
            raise ValueError("missing same-tier fallback")
        add(row, kind, members, gid, k=k)
    affected = defaultdict(list)
    for i in items:
        if len(i.entities) > 2:
            raise ValueError("expected one or two entity keys")
        for key in dict.fromkeys(i.entities):
            affected[key].append(i.candidate_id)
    for row in entities:
        key = str(row["entity_key"])
        if any((str(row["tier"]), x) not in points for x in affected[key]):
            raise ValueError("missing S4 same-tier residual path")
        add(row, "S4", tuple(affected[key]), key)
    raw_fc = feature_costs.items() if hasattr(feature_costs, "items") else feature_costs
    norm_fc = []
    for k, v in raw_fc:
        fv = float(v)
        if not k or not isfinite(fv) or fv < 0:
            raise ValueError(f"invalid feature cost {k!r}={v}")
        norm_fc.append((str(k), fv))
    return ReplayBundle(
        tuple(items),
        tuple(specs),
        tuple(results),
        tuple((k, v) for k, v in rates.items() if isinstance(k, str)),
        tuple(calibration),
        tuple(provenance),
        tuple(bucket_specs),
        tuple(norm_fc),
    )
