#!/usr/bin/env python3
"""E17 phase P0: inventory, deterministic group formation, and freeze manifest.

Runs on CPU only. Produces, under `<run_dir>/`:
  sample_manifest/tasks.json        resolved E17 task list with side statistics
  sample_manifest/groups/<...>.parquet  frozen group composition (tier-independent)
  sample_manifest/items/<...>.parquet   frozen item lists for S3 / S4
  inventory.json                    slice sizes, sufficiency checks, cost estimate
  protocol.json                     frozen hashes; written only with --freeze

Nothing here calls a GPU. `--freeze` must not be passed until the inventory has
been reviewed, because P0 results may still change the slice list (README §8).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src import slices as SL  # noqa: E402
from src import structures as ST  # noqa: E402

DEFAULT_CONFIG = EXP_DIR / "config" / "default.yaml"


def preflight(cfg: dict[str, Any]) -> dict[str, Any]:
    missing: list[str] = []
    for key in (
        "e16_manifest_dir", "e16_predictions_dir", "e16_features_dir",
        "e16_bucket_definitions", "e16_cost_ledger",
    ):
        p = SL.resolve_path(cfg, key)
        if not p.exists():
            missing.append(f"{key} -> {p}")
    if missing:
        raise FileNotFoundError(
            "E17 requires frozen E16 artifacts. Missing:\n  " + "\n  ".join(missing)
            + "\nThis checkout holds no run artifacts; P0 must run on the experiment server."
        )
    for rel in cfg["paths"].get("forbidden", []):
        p = REPO_ROOT / rel
        if p.exists():
            print(f"[preflight] forbidden artifact present and will NOT be opened: {rel}", flush=True)
    return {"ok": True, "checked_utc": datetime.now(timezone.utc).isoformat()}


def resolve_task(e16_tasks: list[dict[str, Any]], task_id: str) -> dict[str, Any]:
    for t in e16_tasks:
        if str(t.get("id")) == task_id:
            return t
    # SemCEB slices may be addressed by query id (e.g. semceb_Q047 -> Q047).
    qid = task_id.split("_")[-1]
    for t in e16_tasks:
        if str(t.get("semceb_qid")) == qid:
            return t
    raise KeyError(f"Task {task_id!r} not found in E16 tasks.json (tried semceb_qid={qid!r})")


def _bucket_ids_for(spec_ids: Any, assigned: pd.Series) -> list[int]:
    present = sorted(int(b) for b in assigned.unique() if int(b) >= 0)
    if spec_ids == "all" or spec_ids is None:
        return present
    return [int(b) for b in spec_ids if int(b) in present]


def build_grouped_slices(cfg: dict[str, Any], e16_tasks: list[dict[str, Any]], bucket_defs: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """S1 / S2 slices: assign E16-frozen buckets, then form groups for each k."""
    seed = int(cfg["seed"])
    ks = list(cfg["structures"]["S1_group_existence"]["group_sizes"])
    max_prefill = int(cfg["serving"]["max_prefill_tokens"])
    neg_frac = float(cfg["slices"].get("negative_control_fraction", 0.25))

    records: list[dict[str, Any]] = []
    all_groups: list[dict[str, Any]] = []

    for family in ("sparse_primary", "dense_negative_control"):
        is_neg = family == "dense_negative_control"
        for sl in cfg["slices"].get(family, []):
            tid = str(sl["task_id"])
            tmeta = resolve_task(e16_tasks, tid)
            df = SL.load_task_frame(cfg, tmeta)
            feats = SL.load_task_features(cfg, str(tmeta["id"]))
            merged = df.merge(feats, on="source_candidate_key", how="left", suffixes=("", "_feat"))
            if len(merged) != len(df):
                raise AssertionError(f"[{tid}] feature join changed row count {len(df)} -> {len(merged)}")

            if tid.startswith("semceb_") and tid not in bucket_defs:
                # E16 §4.4 used per-query feature quantiles without reference labels.
                feature = sl["feature"]
                values = merged[feature].dropna().to_numpy(dtype=float)
                separate_zero = sl["variant"].startswith("zero_bucket") and 0 in values
                positive = values[values > 0] if separate_zero else values
                count = int(sl["n_buckets"]) - int(separate_zero)
                edges = np.quantile(positive, np.arange(1, count) / count) if len(positive) else []
                spec = {"kind": "1d", "edges": sorted(set(([0.] if separate_zero else []) + list(edges))),
                        "has_zero_bucket": bool(separate_zero)}
                crit = f"{feature}__{sl['variant']}__k{sl['n_buckets']}"
            else:
                crit, spec = SL.find_bucket_spec(
                    bucket_defs, tid, sl["feature"], sl["variant"], int(sl["n_buckets"])
                )
            merged["bucket"] = SL.assign_buckets(merged, str(sl["feature"]), spec)
            wanted = _bucket_ids_for(sl.get("bucket_ids", "all"), merged["bucket"])

            side_stats = SL.measure_sides(tmeta, df)
            sides = SL.resolve_group_sides(
                tmeta, df, side_stats, allow_long_member_side=bool(sl.get("allow_long_member_side", False))
            )

            merge_buckets = bool(sl.get("merge_buckets", False))
            bucket_sets = [wanted] if (merge_buckets and len(wanted) > 1) else [[b] for b in wanted]

            for bset in bucket_sets:
                sub = merged[merged["bucket"].isin(bset)]
                bucket_label = "+".join(f"b{b}" for b in bset)
                if is_neg:
                    # §4.2: negative controls are sampled by a label-independent id hash.
                    keep = sub["candidate_id"].astype(str).map(
                        lambda c: int(SL.stable_hash("e17_neg_sample", seed, c)[:8], 16) / 0xFFFFFFFF < neg_frac
                    )
                    sub = sub[keep]
                for split in ("cal", "test"):
                    cell = sub[sub["split"].astype(str) == split]
                    if cell.empty:
                        continue
                    for k in ks:
                        bucket_id = f"{tmeta['id']}::{crit}::{bucket_label}"
                        groups = SL.form_groups(
                            tmeta, cell, bucket_id=bucket_id, k=k, seed=seed,
                            sides=sides, max_prefill_tokens=max_prefill,
                        )
                        for g in groups:
                            g.update(SL.group_truth(g["member_labels"]))
                            g["family"] = family
                            g["criterion"] = crit
                            g["bucket"] = bucket_label
                        suff = SL.check_slice_sufficiency(groups, cfg)
                        records.append({
                            "task_id": str(tmeta["id"]), "config_task_id": tid, "family": family,
                            "criterion": crit, "bucket_spec": spec,
                            "bucket": bucket_label, "merged_bucket_ids": list(bset),
                            "split": split, "k": k,
                            "structures": list(sl.get("structures", ["S1", "S2"])),
                            "n_candidates": int(len(cell)),
                            "n_positive": int(pd.to_numeric(cell["label"], errors="coerce").fillna(0).sum()),
                            "n_unknown": int(pd.to_numeric(cell["label"], errors="coerce").isna().sum()),
                            "sides": sides, "side_stats": side_stats,
                            "n_degraded_groups": sum(1 for g in groups if g["degraded_from_k"]),
                            **suff,
                        })
                        all_groups.extend(groups)
    return records, all_groups


def _apply_internal_entity_split(
    tmeta: dict[str, Any], df: pd.DataFrame, seed: int, tid: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministically partition a self-join task into entity-disjoint cal/test splits."""
    l_alias, r_alias = ST.P._resolve_aliases(tmeta)

    def _ent_hash(raw: str, alias: str) -> str:
        return SL.stable_hash(json.dumps(json.loads(raw)[alias], sort_keys=True, ensure_ascii=False))

    l_h = df["inputs_json"].map(lambda s: _ent_hash(s, l_alias))
    r_h = df["inputs_json"].map(lambda s: _ent_hash(s, r_alias))
    ents = sorted(set(l_h) | set(r_h), key=lambda h: SL.stable_hash("e17_entity_split", seed, tid, h))
    half = len(ents) // 2
    cal_ents = set(ents[:half])
    test_ents = set(ents[half:])
    is_cal = l_h.isin(cal_ents) & r_h.isin(cal_ents)
    is_test = l_h.isin(test_ents) & r_h.isin(test_ents)

    out = df[is_cal | is_test].copy()
    out["split"] = np.where(is_cal[is_cal | is_test], "cal", "test")
    cal_gids = set(out.loc[out["split"] == "cal", "group_id"].astype(str))
    test_gids = set(out.loc[out["split"] == "test", "group_id"].astype(str))
    if cal_gids & test_gids:
        raise AssertionError(f"[{tid}] internal entity split leaked group_ids: {len(cal_gids & test_gids)}")
    info = {
        "n_entities_total": len(ents),
        "n_entities_cal": len(cal_ents),
        "n_entities_test": len(test_ents),
        "n_dropped_cross_pairs": int((~is_cal & ~is_test).sum()),
    }
    return out, info


def build_pointwise_slices(cfg: dict[str, Any], e16_tasks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """S3 / S4 slices: no grouping, just a frozen item list per task and split."""
    neg_frac = float(cfg["slices"].get("negative_control_fraction", 0.25))
    seed = int(cfg["seed"])
    records: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []

    families = {
        "truncation_primary": ("S3_field_truncation", False),
        "truncation_negative_control": ("S3_field_truncation", True),
        "score_primary": ("S4_score_1d", False),
        "score_negative_control": ("S4_score_1d", True),
    }
    for family, (structure, is_neg) in families.items():
        for sl in cfg["slices"].get(family, []):
            tid = str(sl["task_id"])
            tmeta = resolve_task(e16_tasks, tid)
            df = SL.load_task_frame(cfg, tmeta)
            split_scheme = "e16_frozen"
            entity_split_info: dict[str, Any] | None = None
            if sl.get("internal_entity_split", False):
                df, entity_split_info = _apply_internal_entity_split(tmeta, df, seed, tid)
                split_scheme = "internal_entity_disjoint"
            sample_neg = bool(sl.get("sample_negative", is_neg))
            if sample_neg:
                keep = df["candidate_id"].astype(str).map(
                    lambda c: int(SL.stable_hash("e17_neg_sample", seed, c)[:8], 16) / 0xFFFFFFFF < neg_frac
                )
                df = df[keep]
            view = None
            trunc_stats: dict[str, Any] | None = None
            sides = None
            if str(tmeta["op"]) == "join":
                side_stats = SL.measure_sides(tmeta, df)
                sides = SL.resolve_group_sides(
                    tmeta, df, side_stats, allow_long_member_side=True  # S3/S4 do not group; no saving rule applies
                )
            if structure == "S3_field_truncation":
                view = cfg.get("truncation_views", {}).get(tid)
                if view is None:
                    raise KeyError(f"S3 slice {tid!r} has no truncation_views entry; fill it after P0 inventory")
                tm_v = dict(tmeta)
                if sides is not None:
                    tm_v["_shared_alias"] = sides["shared_alias"]
                sample_n = min(500, len(df))
                fl, vl = [], []
                for raw in df["inputs_json"].iloc[:sample_n]:
                    vs = ST.view_spec_record(tm_v, json.loads(raw), view)
                    fl.append(vs["full_rendered_len"])
                    vl.append(vs["view_rendered_len"])
                if fl:
                    fl_a, vl_a = np.asarray(fl, dtype=float), np.asarray(vl, dtype=float)
                    trunc_stats = {
                        "sampled": sample_n,
                        "full_mean_len": round(float(fl_a.mean()), 1),
                        "view_mean_len": round(float(vl_a.mean()), 1),
                        "length_ratio": round(float(vl_a.mean() / max(1.0, fl_a.mean())), 4),
                        "pct_truncated": round(float((vl_a < fl_a).mean() * 100.0), 1),
                    }
            score_regime = sl.get("score_regime")
            for split in ("cal", "test"):
                cell = df[df["split"].astype(str) == split]
                if cell.empty:
                    continue
                for r in cell.itertuples(index=False):
                    items.append({
                        "task_id": str(tmeta["id"]), "structure": structure, "family": family,
                        "split": split, "split_scheme": split_scheme,
                        "score_regime": score_regime or "",
                        "candidate_id": str(r.candidate_id),
                        "source_candidate_key": str(r.source_candidate_key),
                        "group_id": str(r.group_id),
                        "label": None if pd.isna(r.label) else int(r.label),
                    })
                rec: dict[str, Any] = {
                    "task_id": str(tmeta["id"]), "config_task_id": tid, "family": family,
                    "structure": structure, "split": split, "split_scheme": split_scheme,
                    "n_candidates": int(len(cell)),
                    "n_positive": int(pd.to_numeric(cell["label"], errors="coerce").fillna(0).sum()),
                    "n_unknown": int(pd.to_numeric(cell["label"], errors="coerce").isna().sum()),
                    "view": view, "sides": sides,
                }
                if trunc_stats is not None:
                    rec["truncation_stats"] = trunc_stats
                if score_regime is not None:
                    rec["score_regime"] = score_regime
                if entity_split_info is not None:
                    rec["entity_split_info"] = entity_split_info
                records.append(rec)
    return records, items


def estimate_cost(cfg: dict[str, Any], grouped: list[dict[str, Any]], pointwise: list[dict[str, Any]], groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Rough call-count estimate. Card-seconds are left null until P2 measures them.

    Deliberately reports calls, not hours: the prefill cost curve under bidirectional
    attention is unmeasured (README §7), so any hour figure here would be invented.
    """
    n_group_calls = len(groups)
    n_point_calls = sum(r["n_candidates"] for r in pointwise)
    tiers = list(cfg["active_tiers"])
    structures_grouped = 2  # S1 and S2 share the same group composition
    return {
        "n_frozen_groups": n_group_calls,
        "n_group_calls_per_tier": n_group_calls * structures_grouped,
        "n_pointwise_calls_per_tier": n_point_calls,
        "n_tiers": len(tiers),
        "total_calls_all_tiers": (n_group_calls * structures_grouped + n_point_calls) * len(tiers),
        "gpu_card_hours": None,
        "note": (
            "Card-hours intentionally null: the prefill cost curve for long grouped inputs "
            "under disabled RadixCache is unmeasured. P2 fills it in."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="E17 P0: inventory and freeze manifest (CPU only).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--freeze", action="store_true", help="Write protocol.json. Only after the inventory is reviewed.")
    args = ap.parse_args()

    cfg = SL.load_config(args.config)
    run_dir = SL.resolve_path(cfg, "run_dir")
    if (run_dir / "protocol.json").exists():
        SL.check_protocol(cfg)
        print(f"[P0] Using the frozen manifest at {run_dir}")
        return
    man_dir = run_dir / "sample_manifest"
    (man_dir / "groups").mkdir(parents=True, exist_ok=True)
    (man_dir / "items").mkdir(parents=True, exist_ok=True)

    pf = preflight(cfg)
    e16_tasks = SL.load_e16_tasks(cfg)
    bucket_defs = SL.load_bucket_definitions(cfg)

    grouped_rec, groups = build_grouped_slices(cfg, e16_tasks, bucket_defs)
    point_rec, items = build_pointwise_slices(cfg, e16_tasks)

    # Validate every fallback before the first expensive structure call.
    needed = {(g["task_id"], cid, skey) for g in groups for cid, skey in
              zip(g["member_candidate_ids"], g["member_source_keys"])}
    needed.update((i["task_id"], i["candidate_id"], i["source_candidate_key"]) for i in items)
    for tier in cfg["active_tiers"]:
        missing = needed.copy()
        for task in sorted({r[0] for r in needed}):
            path = SL.resolve_path(cfg, "e16_predictions_dir") / tier / f"{task}.jsonl"
            with path.open() as stream:
                for line in stream:
                    r = json.loads(line)
                    if (not r["invalid"] and r["protocol"] == ST.BASE_PROTOCOL and r["tier"] == tier
                            and r["task_id"] == task):
                        missing.discard((task, str(r["candidate_id"]), str(r["source_candidate_key"])))
        if missing:
            raise ValueError(f"{tier}: {len(missing)} missing S0 fallbacks; example {min(missing)}")

    if groups:
        gdf = pd.DataFrame(groups)
        for (tid, k), sub in gdf.groupby(["task_id", "requested_k"]):
            sub.to_parquet(man_dir / "groups" / f"{tid}__k{k}.parquet", index=False)
    if items:
        idf = pd.DataFrame(items)
        for (tid, structure), sub in idf.groupby(["task_id", "structure"]):
            sub.to_parquet(man_dir / "items" / f"{tid}__{structure}.parquet", index=False)

    tasks_out = [
        {"task_id": r["task_id"], "config_task_id": r["config_task_id"], "family": r["family"],
         "kind": "grouped", "criterion": r["criterion"], "bucket": r["bucket"], "split": r["split"],
         "k": r["k"], "sides": r["sides"], "sufficient": r["sufficient"]}
        for r in grouped_rec
    ] + [
        {"task_id": r["task_id"], "config_task_id": r["config_task_id"], "family": r["family"],
         "kind": "pointwise", "structure": r["structure"], "split": r["split"],
         "split_scheme": r.get("split_scheme", "e16_frozen"),
         "score_regime": r.get("score_regime"), "view": r["view"]}
        for r in point_rec
    ]
    (man_dir / "tasks.json").write_text(json.dumps(tasks_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    inventory = {
        "experiment": cfg["experiment"], "seed": cfg["seed"], "preflight": pf,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "grouped_slices": grouped_rec, "pointwise_slices": point_rec,
        "cost_estimate": estimate_cost(cfg, grouped_rec, point_rec, groups),
        "insufficient_slices": [r for r in grouped_rec if not r["sufficient"]],
    }
    (run_dir / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    print(f"[P0] grouped slices: {len(grouped_rec)} | frozen groups: {len(groups):,}", flush=True)
    print(f"[P0] pointwise slices: {len(point_rec)} | items: {len(items):,}", flush=True)
    bad = inventory["insufficient_slices"]
    if bad:
        print(f"[P0] WARNING: {len(bad)} slice(s) below the §4.2 minimum; see inventory.json", flush=True)

    if args.freeze:
        protocol = {
            "experiment": cfg["experiment"],
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "seed": cfg["seed"],
            "base_protocol": ST.BASE_PROTOCOL,
            "structure_version": ST.STRUCTURE_VERSION,
            "structure_template_hashes": {s: ST.structure_template_hash(s) for s in ST.STRUCTURE_IDS},
            "active_tiers": cfg["active_tiers"],
            "decision_rule": cfg["decision_rule"],
            "fallback_policy": cfg["fallback_policy"],
            "objectives": cfg["objectives"],
            "statistics": cfg["statistics"],
            "config_sha256": ST.P.sha256_text(args.config.read_text(encoding="utf-8")),
            "n_frozen_groups": len(groups),
        }
        (run_dir / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[P0] protocol frozen -> {run_dir / 'protocol.json'}", flush=True)
    else:
        print("[P0] inventory only; pass --freeze after review to write protocol.json", flush=True)


if __name__ == "__main__":
    main()
