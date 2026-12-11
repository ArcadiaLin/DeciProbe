"""E17 slice selection and deterministic group formation.

Reads only E16 frozen artifacts (manifest parquets, feature parquets, and the
`cal`-fitted `bucket_definitions.json`). E17 never refits bucket edges and never
reruns pointwise judgements.

Group construction is a pure function of (bucket id, seed, k) and is therefore
identical across tiers, which §5.3 of the protocol requires.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]

# Conservative chars-per-token floor used for tier-independent prefill budgeting.
# Deliberately pessimistic: a lower value over-estimates tokens and degrades k earlier.
CHARS_PER_TOKEN_FLOOR = 2.2
PREFILL_SAFETY_MARGIN = 0.90


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_rel = raw.get("base_config")
    cfg = deep_merge(yaml.safe_load((config_path.parent / base_rel).read_text(encoding="utf-8")), raw) if base_rel else raw
    cfg["_resolved_config_path"] = str(config_path.resolve())
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else (REPO_ROOT / p)


def check_protocol(cfg: dict[str, Any]) -> None:
    from . import structures as ST
    protocol = json.loads((resolve_path(cfg, "run_dir") / "protocol.json").read_text())
    config_digest = hashlib.sha256(Path(cfg["_resolved_config_path"]).read_bytes()).hexdigest()
    if protocol["config_sha256"] != config_digest or any(
        protocol["structure_template_hashes"][s] != ST.structure_template_hash(s)
        for s in ST.STRUCTURE_IDS
    ):
        raise ValueError("Frozen configuration or structure templates differ from this checkout")


def stable_hash(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def stable_rank(seed: int, candidate_id: str) -> str:
    """§4.3 rule 3: member order comes from a seeded id hash, never from a score."""
    return stable_hash("e17_member_order", seed, candidate_id)


# ---------------------------------------------------------------------------
# E16 artifact loading
# ---------------------------------------------------------------------------

def load_e16_tasks(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    man_dir = resolve_path(cfg, "e16_manifest_dir")
    return json.loads((man_dir / "tasks.json").read_text(encoding="utf-8"))


def load_task_frame(cfg: dict[str, Any], tmeta: dict[str, Any]) -> pd.DataFrame:
    man_dir = resolve_path(cfg, "e16_manifest_dir")
    filters = None
    if tmeta["id"] == "biodex_reaction":
        filters = [("nested_slice", "in", ["100", "250"])]
    return pd.read_parquet(man_dir / tmeta["parquet_relpath"], filters=filters)


def load_task_features(cfg: dict[str, Any], task_id: str) -> pd.DataFrame:
    feat_dir = resolve_path(cfg, "e16_features_dir")
    return pd.read_parquet(feat_dir / f"{task_id}.parquet")


def load_bucket_definitions(cfg: dict[str, Any]) -> dict[str, Any]:
    return json.loads(resolve_path(cfg, "e16_bucket_definitions").read_text(encoding="utf-8"))


def find_bucket_spec(
    bucket_defs: dict[str, Any],
    task_id: str,
    feature: str,
    variant: str,
    n_buckets: int,
) -> tuple[str, dict[str, Any]]:
    """Locate the E16 `cal`-frozen spec. Returns (criterion_name, spec)."""
    name = f"{feature}__{variant}__k{n_buckets}"
    per_task = bucket_defs.get(task_id)
    if not isinstance(per_task, dict):
        raise KeyError(f"E16 bucket_definitions.json has no entry for task {task_id!r}")
    if name in per_task:
        return name, per_task[name]
    # E16 writes some criteria without the variant segment when the variant is `quantile`.
    alt = f"{feature}__k{n_buckets}"
    if alt in per_task:
        return alt, per_task[alt]
    raise KeyError(
        f"No frozen bucket spec {name!r} (or {alt!r}) for task {task_id!r}. "
        f"Available: {sorted(per_task)[:12]}"
    )


def assign_buckets(df_feat: pd.DataFrame, feature: str, spec: dict[str, Any]) -> np.ndarray:
    if spec["kind"] != "1d":
        raise ValueError(f"Expected one-dimensional bucket boundaries for {feature}")
    values = df_feat[feature].to_numpy(dtype=float)
    bins = np.searchsorted(spec["edges"], values, side="right")
    if spec["has_zero_bucket"]:
        bins[values <= 0] = 0
    bins[~np.isfinite(values)] = -1
    return bins


# ---------------------------------------------------------------------------
# Side resolution (§4.3 rule 1: group along the short side)
# ---------------------------------------------------------------------------

def measure_sides(tmeta: dict[str, Any], df: pd.DataFrame, sample: int = 256) -> dict[str, Any]:
    """Measure mean rendered length of each join side on a deterministic sample."""
    from . import structures as ST  # local import: structures loads the E16 prompt module

    if str(tmeta["op"]) != "join":
        return {"op": "filter", "shared_alias": None, "member_alias": ST.P._resolve_aliases(tmeta)[0]}
    l_alias, r_alias = ST.P._resolve_aliases(tmeta)
    keys = df["source_candidate_key"].tolist()
    idx = sorted(range(len(keys)), key=lambda i: stable_hash("side_sample", keys[i]))[:sample]
    l_lens, r_lens = [], []
    for i in idx:
        inputs = json.loads(df.iloc[i]["inputs_json"])
        l_lens.append(ST.rendered_side_len(tmeta, l_alias, inputs[l_alias]))
        r_lens.append(ST.rendered_side_len(tmeta, r_alias, inputs[r_alias]))
    l_mean, r_mean = float(np.mean(l_lens)), float(np.mean(r_lens))
    # The shared side is the one held constant within a group, i.e. the side keyed by group_id.
    # We report both means so the caller can enforce the short-member-side rule.
    return {
        "op": "join",
        "left_alias": l_alias,
        "right_alias": r_alias,
        "left_mean_rendered_len": round(l_mean, 1),
        "right_mean_rendered_len": round(r_mean, 1),
        "n_sampled": len(idx),
    }


def resolve_group_sides(
    tmeta: dict[str, Any],
    df: pd.DataFrame,
    side_stats: dict[str, Any],
    allow_long_member_side: bool,
) -> dict[str, Any]:
    """Decide shared/member alias and enforce §4.3 rule 1.

    The shared side is whichever alias `group_id` keys, because members of a group
    must come from one shared-side entity (rule 2). We then check that the member
    side is the shorter one; grouping along the long side yields no saving and is
    rejected unless the slice explicitly opts in (negative controls).
    """
    from . import structures as ST

    if side_stats["op"] == "filter":
        return {
            "shared_alias": None,
            "member_alias": side_stats["member_alias"],
            "member_side_ratio": None,
            "short_member_side": True,
        }

    l_alias, r_alias = side_stats["left_alias"], side_stats["right_alias"]
    l_mean, r_mean = side_stats["left_mean_rendered_len"], side_stats["right_mean_rendered_len"]

    # Determine which side is constant within a group_id by counting distinct rendered
    # values per group on a sample; the constant side is the shared one.
    sample_groups = list(dict.fromkeys(df["group_id"].astype(str).tolist()))[:32]
    sub = df[df["group_id"].astype(str).isin(sample_groups)]
    l_uni, r_uni = set(), set()
    for _, row in sub.iterrows():
        inputs = json.loads(row["inputs_json"])
        l_uni.add((str(row["group_id"]), ST.P.sha256_text(json.dumps(inputs[l_alias], sort_keys=True, ensure_ascii=False))))
        r_uni.add((str(row["group_id"]), ST.P.sha256_text(json.dumps(inputs[r_alias], sort_keys=True, ensure_ascii=False))))
    l_per_group = len(l_uni) / max(1, len(sample_groups))
    r_per_group = len(r_uni) / max(1, len(sample_groups))
    shared_alias = l_alias if l_per_group <= r_per_group else r_alias
    member_alias = r_alias if shared_alias == l_alias else l_alias

    shared_mean = l_mean if shared_alias == l_alias else r_mean
    member_mean = r_mean if shared_alias == l_alias else l_mean
    ratio = member_mean / max(1.0, shared_mean)
    short_member = member_mean <= shared_mean
    if not short_member and not allow_long_member_side:
        raise AssertionError(
            f"[{tmeta['id']}] grouping would run along the LONG side "
            f"(member={member_alias} mean={member_mean:.0f} > shared={shared_alias} mean={shared_mean:.0f}). "
            "This yields no saving; set allow_long_member_side: true on the slice to opt in deliberately."
        )
    return {
        "shared_alias": shared_alias,
        "member_alias": member_alias,
        "shared_mean_rendered_len": shared_mean,
        "member_mean_rendered_len": member_mean,
        "member_side_ratio": round(ratio, 4),
        "short_member_side": bool(short_member),
        "uniques_per_group": {"left": round(l_per_group, 3), "right": round(r_per_group, 3)},
    }


# ---------------------------------------------------------------------------
# Group formation
# ---------------------------------------------------------------------------

def _prefill_char_budget(max_prefill_tokens: int) -> int:
    return int(max_prefill_tokens * CHARS_PER_TOKEN_FLOOR * PREFILL_SAFETY_MARGIN)


def form_groups(
    tmeta: dict[str, Any],
    df_bucket: pd.DataFrame,
    *,
    bucket_id: str,
    k: int,
    seed: int,
    sides: dict[str, Any],
    max_prefill_tokens: int,
) -> list[dict[str, Any]]:
    """Form groups inside one (task, bucket, k, split) cell.

    Deterministic and tier-independent: members are ordered by a seeded id hash,
    never by score, so bucket information does not leak into group composition a
    second time. Oversized groups are degraded by a character budget computed from
    a conservative chars-per-token floor, so degradation is also tier-independent.
    """
    from . import structures as ST

    shared_alias = sides["shared_alias"]
    member_alias = sides["member_alias"]
    char_budget = _prefill_char_budget(max_prefill_tokens)
    groups: list[dict[str, Any]] = []

    # Rule 2: members of a group share one shared-side entity (group_id).
    if shared_alias is None:
        partitions = [(None, df_bucket)]
    else:
        # Split keys are statistical clusters and need not identify identical evidence.
        def shared_value(raw: str) -> str:
            return stable_hash(json.dumps(json.loads(raw)[shared_alias], sort_keys=True))
        partitions = df_bucket.groupby([df_bucket["group_id"], df_bucket["inputs_json"].map(shared_value)], sort=True)
    for shared_key, sub in partitions:
        rows = sorted(
            (r for r in sub.itertuples(index=False)),
            key=lambda r: stable_rank(seed, str(r.candidate_id)),
        )
        shared_inputs = None
        if shared_alias is not None:
            shared_inputs = json.loads(rows[0].inputs_json)[shared_alias]
            shared_len = ST.rendered_side_len(tmeta, shared_alias, shared_inputs)
        else:
            shared_len = 0

        pos = 0
        while pos < len(rows):
            chunk = rows[pos : pos + k]
            # Degrade k until the rendered group fits the prefill character budget.
            degraded_from = None
            while len(chunk) > 2:
                member_len = sum(
                    ST.rendered_side_len(tmeta, member_alias, json.loads(r.inputs_json)[member_alias])
                    for r in chunk
                )
                if shared_len + member_len <= char_budget:
                    break
                degraded_from = degraded_from or len(chunk)
                chunk = chunk[: len(chunk) // 2]
            groups.append({
                "group_key": stable_hash(bucket_id, seed, k, *(r.candidate_id for r in chunk)),
                "task_id": str(tmeta["id"]),
                "bucket_id": bucket_id,
                "requested_k": k,
                "group_size": len(chunk),
                "degraded_from_k": degraded_from,
                "shared_group_id": str(chunk[0].group_id) if shared_key is not None else stable_hash(*(r.candidate_id for r in chunk)),
                "source_group_ids": [str(r.group_id) for r in chunk],
                "shared_alias": shared_alias,
                "member_alias": member_alias,
                "split": str(chunk[0].split),
                "member_candidate_ids": [str(r.candidate_id) for r in chunk],
                "member_source_keys": [str(r.source_candidate_key) for r in chunk],
                "member_labels": [None if pd.isna(r.label) else int(r.label) for r in chunk],
            })
            pos += len(chunk)
    return groups


def group_truth(member_labels: Iterable[Any]) -> dict[str, Any]:
    """§5.1 `group_label` and `witness_true_index`.

    Groups containing an unknown label are flagged; they are excluded from utility
    accounting but kept in the ledger, matching E16's treatment of unknowns.
    """
    labels = list(member_labels)
    if any(l is None for l in labels):
        return {"group_label": None, "witness_true_index": None, "n_positive": None, "has_unknown": True}
    n_pos = sum(int(l) for l in labels)
    witness = labels.index(1) if n_pos == 1 else None
    return {
        "group_label": int(n_pos > 0),
        "witness_true_index": witness,
        "n_positive": n_pos,
        "has_unknown": False,
    }


def check_slice_sufficiency(groups: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """§4.2 minimum size: >= 40 groups and >= 3 independent source groups per slice."""
    g = cfg["grouping"]
    n_groups = len(groups)
    n_sources = len({key for x in groups for key in x["source_group_ids"]})
    ok = n_groups >= int(g["min_groups_per_slice"]) and n_sources >= int(g["min_source_groups_per_slice"])
    return {
        "n_groups": n_groups,
        "n_source_groups": n_sources,
        "sufficient": bool(ok),
        "action": "ok" if ok else str(g["undersized_slice"]),
    }
