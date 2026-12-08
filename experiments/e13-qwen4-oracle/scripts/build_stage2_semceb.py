#!/usr/bin/env python3
"""Validate Stage 2 (SemCEB full 89 queries) Qwen4 labels, build Parquet + compat caches, and compare vs E2 27B."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from src.prompts import (  # noqa: E402
    PLACEHOLDER_RE,
    PROMPT_VERSION,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    parse_dataset_aliases,
)
from src.provenance import (  # noqa: E402
    freeze_or_verify_stage_manifest,
    read_jsonl_records,
    sha256_file,
    verify_semceb_e02_manifest,
)
from src.workloads import list_semceb_jobs, load_semceb_tables  # noqa: E402

PRODUCT_ID_COLS = ("parent_asin",)
REVIEW_ID_COLS = ("asin", "user_id", "parent_asin", "timestamp_ms")
SLICE_SF_TAG = {
    "filter_products": ("1000", 1000),
    "filter_reviews": ("1000", 1000),
    "join_products_products": ("100", 100),
    "join_reviews_reviews": ("10", 10),
    "join_products_reviews": ("100_strat100", "100_strat100"),
}


def cohen_kappa(y1: np.ndarray, y2: np.ndarray) -> float | None:
    if len(y1) == 0:
        return None
    p_o = float(np.mean(y1 == y2))
    p1 = float(np.mean(y1 == 1))
    p2 = float(np.mean(y2 == 1))
    p_e = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def make_semceb_cache_key(q: dict, model_name: str, scale_factor: int | str) -> str:
    aliases = parse_dataset_aliases(q["datasets"])
    datasets_str = ", ".join(f"{alias}:{table}" for alias, table in aliases)
    if q["op"] == "filter":
        query_str = PLACEHOLDER_RE.sub(lambda m: f"{{{m.group(1).split('.')[-1]}}}", q["filter"])
        sys_prompt = SYSTEM_PROMPT_FILTER
    else:
        query_str = q["filter"]
        sys_prompt = SYSTEM_PROMPT_JOIN
    key_data = {
        "model_name": model_name,
        "system_prompt": sys_prompt,
        "query_type": q["op"],
        "datasets": datasets_str,
        "scale_factor": scale_factor,
        "query": query_str,
    }
    return " | ".join(f"{k}='{v}'" for k, v in key_data.items())


def build_semceb_positive_df(
    q: dict,
    positive_keys: list[tuple[str, str]],
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    left_df = tables[q["left_table"]].set_index("doc_id")
    l_id_cols = PRODUCT_ID_COLS if "products" in q["left_table"] else REVIEW_ID_COLS
    if q["op"] == "filter":
        if not positive_keys:
            return pd.DataFrame({c: pd.Series(dtype=left_df[c].dtype) for c in l_id_cols})
        return left_df.loc[[k[0] for k in positive_keys], list(l_id_cols)].reset_index(drop=True)

    (l_alias, _), (r_alias, _) = parse_dataset_aliases(q["datasets"])
    right_df = tables[q["right_table"]].set_index("doc_id")
    r_id_cols = PRODUCT_ID_COLS if "products" in q["right_table"] else REVIEW_ID_COLS
    if not positive_keys:
        cols = {f"{l_alias}.{c}": pd.Series(dtype=left_df[c].dtype) for c in l_id_cols}
        cols.update({f"{r_alias}.{c}": pd.Series(dtype=right_df[c].dtype) for c in r_id_cols})
        return pd.DataFrame(cols)
    l_part = left_df.loc[[k[0] for k in positive_keys], list(l_id_cols)].reset_index(drop=True)
    l_part.columns = [f"{l_alias}.{c}" for c in l_id_cols]
    r_part = right_df.loc[[k[1] for k in positive_keys], list(r_id_cols)].reset_index(drop=True)
    r_part.columns = [f"{r_alias}.{c}" for c in r_id_cols]
    return pd.concat([l_part, r_part], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate & build Stage 2 SemCEB Qwen4 dataset + E2 27B comparison.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    llm_cfg = cfg["llm"]
    e02_dir = (EXP_DIR / paths["e02_dir"]).resolve()
    raw_dir = (EXP_DIR / paths["semceb_raw_dir"]).resolve()
    out_dir = (EXP_DIR / paths["semceb_dataset_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    compat_dir = out_dir / "semceb_compat"
    compat_dir.mkdir(parents=True, exist_ok=True)

    e02_manifest = verify_semceb_e02_manifest(e02_dir)
    input_checksums = {
        "e02_queries_sha256": e02_manifest["queries_file"]["sha256"],
        **{f"slice_{k}": v["sha256"] for k, v in sorted(e02_manifest["slices"].items())},
    }
    fp, _ = freeze_or_verify_stage_manifest(raw_dir, "stage2_semceb", cfg, input_checksums, allow_create=False)

    jobs = list_semceb_jobs(e02_dir)
    tables = load_semceb_tables(e02_dir)
    model_name = str(llm_cfg["model"])
    prompt_version = str(cfg.get("prompt_version", PROMPT_VERSION))

    # Load E2 Qwen3.8-27B frozen labels (read-only) for exact item-level comparison
    e2_filt = pd.read_parquet(e02_dir / "outputs/dataset/filter_labels.parquet")
    e2_join = pd.read_parquet(e02_dir / "outputs/dataset/join_labels.parquet")
    e2_filt_by_q = {
        int(qid): dict(zip(g["doc_id"].astype(str), g["verdict"].astype(int)))
        for qid, g in e2_filt.groupby("query_id")
    }
    e2_join_by_q = {
        int(qid): dict(zip(zip(g["left_doc_id"].astype(str), g["right_doc_id"].astype(str)), g["verdict"].astype(int)))
        for qid, g in e2_join.groupby("query_id")
    }

    filter_rows: list[dict[str, Any]] = []
    join_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    compat_caches: dict[str, dict[str, Any]] = {}
    all_complete = True
    key_checks: dict[str, Any] = {}

    for job in jobs:
        q = job.meta
        qid_int = int(job.raw_query_id)
        l_ids = tables[q["left_table"]]["doc_id"].astype(str).tolist()
        if job.op == "filter":
            ordered_keys = [(lid, "") for lid in l_ids]
        else:
            r_ids = tables[q["right_table"]]["doc_id"].astype(str).tolist()
            ordered_keys = [(lid, rid) for lid in l_ids for rid in r_ids]
        expected_set = set(ordered_keys)

        valid_recs, corrupted = read_jsonl_records(raw_dir / job.raw_filename)
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        invalid = 0
        for rec in valid_recs:
            k = (str(rec.get("left_doc_id", "")), str(rec.get("right_doc_id", "")))
            ok_prov = (
                int(rec.get("query_id", -1)) == qid_int
                and rec.get("slice") == job.slice_name
                and rec.get("run_fingerprint") == fp
                and rec.get("model") == model_name
                and rec.get("prompt_version") == prompt_version
                and k in expected_set
            )
            if not ok_prov:
                invalid += 1
                continue
            if rec.get("verdict") in (0, 1):
                dedup[k] = rec

        missing = len(expected_set - set(dedup))
        complete = (missing == 0 and invalid == 0)
        if not complete:
            all_complete = False
            print(f"[INCOMPLETE] {job.query_id}: missing={missing}, invalid={invalid}, corrupted={len(corrupted)}")
            continue

        pos_keys: list[tuple[str, str]] = []
        y_q4: list[int] = []
        y_e2: list[int] = []
        repaired_cnt = 0
        pt_sum = ct_sum = cached_sum = 0

        e2_map = e2_filt_by_q[qid_int] if job.op == "filter" else e2_join_by_q[qid_int]
        for k in ordered_keys:
            rec = dedup[k]
            v = int(rec["verdict"])
            y_q4.append(v)
            y_e2.append(e2_map[k[0]] if job.op == "filter" else e2_map[k])
            if v == 1:
                pos_keys.append(k)
            if rec.get("repaired"):
                repaired_cnt += 1
            pt_sum += int(rec.get("prompt_tokens", 0))
            cached_sum += int(rec.get("cached_tokens", 0))
            ct_sum += int(rec.get("completion_tokens", 0))

            if job.op == "filter":
                filter_rows.append(
                    {
                        "query_id": qid_int,
                        "slice": job.slice_name,
                        "doc_id": k[0],
                        "verdict": v,
                        "repaired": bool(rec.get("repaired", False)),
                        "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                        "cached_tokens": int(rec.get("cached_tokens", 0)),
                        "completion_tokens": int(rec.get("completion_tokens", 0)),
                    }
                )
            else:
                join_rows.append(
                    {
                        "query_id": qid_int,
                        "slice": job.slice_name,
                        "left_doc_id": k[0],
                        "right_doc_id": k[1],
                        "verdict": v,
                        "repaired": bool(rec.get("repaired", False)),
                        "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                        "cached_tokens": int(rec.get("cached_tokens", 0)),
                        "completion_tokens": int(rec.get("completion_tokens", 0)),
                    }
                )

        yq = np.asarray(y_q4, dtype=int)
        ye = np.asarray(y_e2, dtype=int)
        q4_pos = int(np.sum(yq == 1))
        e2_pos = int(np.sum(ye == 1))
        q4_sel = q4_pos / len(yq)
        e2_sel = e2_pos / len(ye)
        agree = float(np.mean(yq == ye))
        kap = cohen_kappa(ye, yq)

        summary_rows.append(
            {
                "query_id": qid_int,
                "query_key": job.query_id,
                "op": job.op,
                "slice": job.slice_name,
                "n_items": len(yq),
                "qwen4_pos": q4_pos,
                "qwen4_sel": round(q4_sel, 6),
                "e2_27b_pos": e2_pos,
                "e2_27b_sel": round(e2_sel, 6),
                "delta_sel_pp": round((q4_sel - e2_sel) * 100.0, 2),
                "agreement": round(agree, 4),
                "cohen_kappa": kap,
                "repaired_count": repaired_cnt,
                "prompt_tokens": pt_sum,
                "cached_tokens": cached_sum,
                "cache_hit_rate": round(cached_sum / max(1, pt_sum), 4),
                "completion_tokens": ct_sum,
            }
        )

        # SemCEB compat cache entry
        sf_tag, sf_val = SLICE_SF_TAG[job.slice_name]
        cache_key = make_semceb_cache_key(q, model_name, sf_val)
        pos_df = build_semceb_positive_df(q, pos_keys, tables)
        compat_caches.setdefault(sf_tag, {})[cache_key] = pos_df.to_dict(orient="split")

        # Record special sanity checks (Q010, Q037, Q007, Q040, Q064, Q069, Q065, Q093)
        if qid_int in (10, 37, 7, 40, 64, 69, 65, 93):
            extra: dict[str, Any] = {
                "n_items": len(yq),
                "qwen4_pos": q4_pos,
                "qwen4_sel_pct": round(q4_sel * 100.0, 2),
                "e2_27b_pos": e2_pos,
                "e2_27b_sel_pct": round(e2_sel * 100.0, 2),
                "delta_pp": round((q4_sel - e2_sel) * 100.0, 2),
                "agreement": round(agree, 4),
                "cohen_kappa": kap,
            }
            if qid_int in (64, 69):
                # Antisymmetry violation check on self-join: both (a,b) and (b,a) marked TRUE
                vmap = {k: int(dedup[k]["verdict"]) for k in ordered_keys}
                diag_true = sum(1 for lid in l_ids if vmap[(lid, lid)] == 1)
                both_dir_true = sum(
                    1
                    for i, a in enumerate(l_ids)
                    for b in l_ids[i + 1 :]
                    if vmap[(a, b)] == 1 and vmap[(b, a)] == 1
                )
                extra["diag_true"] = diag_true
                extra["antisym_both_true_pairs"] = both_dir_true
            key_checks[f"Q{qid_int:03d}"] = extra

    if not all_complete:
        raise RuntimeError("Stage 2 SemCEB validation failed: incomplete or invalid queries!")

    f_df = pd.DataFrame(filter_rows)
    j_df = pd.DataFrame(join_rows)
    s_df = pd.DataFrame(summary_rows)

    f_path = out_dir / "filter_labels.parquet"
    j_path = out_dir / "join_labels.parquet"
    s_path = out_dir / "query_summary.csv"
    f_df.to_parquet(f_path, index=False)
    j_df.to_parquet(j_path, index=False)
    s_df.to_csv(s_path, index=False)

    compat_hashes = {}
    for sf_tag, cdict in sorted(compat_caches.items()):
        cp = compat_dir / f"ground_truth_cache_{model_name}_sf{sf_tag}.json"
        cp.write_text(json.dumps(cdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        compat_hashes[str(cp.relative_to(out_dir))] = sha256_file(cp)

    slice_summary = {}
    for sl, g in s_df.groupby("slice"):
        slice_summary[str(sl)] = {
            "queries": int(len(g)),
            "total_items": int(g["n_items"].sum()),
            "mean_agreement": round(float(g["agreement"].mean()), 4),
            "median_agreement": round(float(g["agreement"].median()), 4),
            "mean_abs_delta_sel_pp": round(float(g["delta_sel_pp"].abs().mean()), 2),
            "median_abs_delta_sel_pp": round(float(g["delta_sel_pp"].abs().median()), 2),
            "mean_kappa": round(float(g["cohen_kappa"].dropna().mean()), 4),
            "repaired_total": int(g["repaired_count"].sum()),
            "cache_hit_rate": round(float(g["cached_tokens"].sum() / max(1, g["prompt_tokens"].sum())), 4),
        }

    comp_path = out_dir / "semceb_vs_e2_comparison.json"
    comp_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": fp,
        "overall": {
            "queries": int(len(s_df)),
            "total_items": int(s_df["n_items"].sum()),
            "mean_query_agreement": round(float(s_df["agreement"].mean()), 4),
            "median_query_agreement": round(float(s_df["agreement"].median()), 4),
            "mean_abs_delta_sel_pp": round(float(s_df["delta_sel_pp"].abs().mean()), 2),
            "total_repaired": int(s_df["repaired_count"].sum()),
        },
        "by_slice": slice_summary,
        "key_sanity_checks": key_checks,
    }
    comp_path.write_text(json.dumps(comp_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "stage": "stage2_semceb",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": fp,
        "model": model_name,
        "reasoning_effort": str(llm_cfg["reasoning_effort"]),
        "prompt_version": prompt_version,
        "complete": True,
        "total_queries": len(s_df),
        "filter_rows": len(f_df),
        "join_rows": len(j_df),
        "total_rows": len(f_df) + len(j_df),
        "files": {
            "filter_labels.parquet": sha256_file(f_path),
            "join_labels.parquet": sha256_file(j_path),
            "query_summary.csv": sha256_file(s_path),
            "semceb_vs_e2_comparison.json": sha256_file(comp_path),
            **compat_hashes,
        },
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[STAGE 2 BUILT] queries={len(s_df)}, filter={len(f_df):,}, join={len(j_df):,}, complete=True")
    print(json.dumps(comp_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
