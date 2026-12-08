#!/usr/bin/env python3
"""Validate Stage 1 (E11) Qwen4 labels, derive all 18 views, and compare against E11 source references."""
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

from src.prompts import PROMPT_VERSION  # noqa: E402
from src.provenance import (  # noqa: E402
    freeze_or_verify_stage_manifest,
    read_jsonl_records,
    sha256_file,
    verify_e11_manifest,
)
from src.workloads import (  # noqa: E402
    E11_PRIMARY_TO_DERIVED,
    list_e11_jobs,
    load_e11_validation_dataset_class,
)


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate & build Stage 1 E11 Qwen4 dataset and agreement report.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    llm_cfg = cfg["llm"]
    e11_exp_dir = (EXP_DIR / paths["e11_experiment_dir"]).resolve()
    e11_val_root = (EXP_DIR / paths["e11_validation_root"]).resolve()
    raw_dir = (EXP_DIR / paths["e11_raw_dir"]).resolve()
    out_dir = (EXP_DIR / paths["e11_dataset_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    e11_manifest = verify_e11_manifest(e11_val_root)
    input_checksums = {
        "e11_manifest_sha256": sha256_file(e11_val_root / "manifest.json"),
        "e11_queries_sha256": sha256_file(e11_val_root / "queries.json"),
        "e11_build_fingerprint": str(e11_manifest.get("build_fingerprint", "")),
    }
    fp, _ = freeze_or_verify_stage_manifest(raw_dir, "stage1_e11", cfg, input_checksums, allow_create=False)

    VD = load_e11_validation_dataset_class(e11_exp_dir)
    ds = VD(e11_val_root)
    jobs = list_e11_jobs(e11_exp_dir, e11_val_root)

    primary_rows: list[dict[str, Any]] = []
    primary_lookup: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    audit_by_query: dict[str, dict[str, Any]] = {}
    all_complete = True

    for job in jobs:
        domain = pd.read_parquet(e11_val_root / job.meta["candidate_domain"])
        expected_keys: dict[tuple[str, str], str] = {}
        ordered_keys: list[tuple[str, str]] = []
        for row in domain.itertuples(index=False):
            l_id = str(row.left_doc_id)
            r_raw = row.right_doc_id
            r_id = "" if (r_raw is None or (isinstance(r_raw, float) and pd.isna(r_raw))) else str(r_raw)
            k = (l_id, r_id)
            expected_keys[k] = str(row.candidate_id)
            ordered_keys.append(k)

        valid_recs, corrupted = read_jsonl_records(raw_dir / job.raw_filename)
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        invalid = 0
        for rec in valid_recs:
            k = (str(rec.get("left_doc_id", "")), str(rec.get("right_doc_id", "")))
            ok_prov = (
                str(rec.get("query_id")) == job.query_id
                and rec.get("slice") == job.slice_name
                and rec.get("run_fingerprint") == fp
                and rec.get("model") == str(llm_cfg["model"])
                and rec.get("prompt_version") == str(cfg.get("prompt_version", PROMPT_VERSION))
                and k in expected_keys
            )
            if not ok_prov:
                invalid += 1
                continue
            if rec.get("verdict") in (0, 1):
                dedup[k] = rec

        missing = len(set(expected_keys) - set(dedup))
        complete = (missing == 0 and invalid == 0)
        if not complete:
            all_complete = False

        audit_by_query[job.query_id] = {
            "expected": len(expected_keys),
            "labeled": len(dedup),
            "missing": missing,
            "invalid": invalid,
            "corrupted_lines": len(corrupted),
            "repaired": sum(1 for r in dedup.values() if r.get("repaired")),
            "complete": complete,
        }
        primary_lookup[job.query_id] = dedup

        for k in ordered_keys:
            rec = dedup.get(k)
            if rec is None:
                continue
            primary_rows.append(
                {
                    "query_id": job.query_id,
                    "slice": job.slice_name,
                    "op": job.op,
                    "candidate_id": expected_keys[k],
                    "left_doc_id": k[0],
                    "right_doc_id": k[1] if k[1] else None,
                    "verdict": int(rec["verdict"]),
                    "initial_verdict": None if rec.get("initial_verdict") is None else int(rec["initial_verdict"]),
                    "repaired": bool(rec.get("repaired", False)),
                    "finish_reason": str(rec.get("finish_reason", "")),
                    "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                    "cached_tokens": int(rec.get("cached_tokens", 0)),
                    "completion_tokens": int(rec.get("completion_tokens", 0)),
                }
            )

    if not all_complete:
        print(json.dumps(audit_by_query, indent=2))
        raise RuntimeError("Stage 1 E11 validation failed: incomplete or invalid records detected!")

    primary_df = pd.DataFrame(primary_rows)
    primary_path = out_dir / "e11_qwen4_labels_primary.parquet"
    primary_df.to_parquet(primary_path, index=False)

    # Derive all 18 views & compare against E11 source reference labels (read-only)
    all18_rows: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []
    for primary_qid, derived_qid, slice_name in E11_PRIMARY_TO_DERIVED:
        for view_qid in (primary_qid, derived_qid):
            qmeta = ds.queries[view_qid]
            domain = pd.read_parquet(e11_val_root / qmeta["candidate_domain"])
            refs = ds.references(view_qid)
            ref_map = {}
            for rr in refs.itertuples(index=False):
                l_id = str(rr.left_doc_id)
                r_raw = rr.right_doc_id
                r_id = "" if (r_raw is None or (isinstance(r_raw, float) and pd.isna(r_raw))) else str(r_raw)
                ref_map[(l_id, r_id)] = (None if pd.isna(rr.label) else int(rr.label), str(rr.label_status))

            lookup = primary_lookup[primary_qid]
            y_src: list[int] = []
            y_q4: list[int] = []
            unknown_filled = 0
            unknown_pos = 0
            view_pos = 0

            for dom_row in domain.itertuples(index=False):
                l_id = str(dom_row.left_doc_id)
                r_raw = dom_row.right_doc_id
                r_id = "" if (r_raw is None or (isinstance(r_raw, float) and pd.isna(r_raw))) else str(r_raw)
                rec = lookup[(l_id, r_id)]
                v = int(rec["verdict"])
                view_pos += v
                src_lbl, src_status = ref_map[(l_id, r_id)]
                if src_lbl is None:
                    unknown_filled += 1
                    unknown_pos += v
                else:
                    y_src.append(src_lbl)
                    y_q4.append(v)

                all18_rows.append(
                    {
                        "query_id": view_qid,
                        "source_primary_query_id": primary_qid,
                        "slice": slice_name,
                        "op": str(qmeta["op"]),
                        "candidate_id": str(dom_row.candidate_id),
                        "left_doc_id": l_id,
                        "right_doc_id": r_id if r_id else None,
                        "qwen4_verdict": v,
                        "source_ref_label": src_lbl,
                        "source_label_status": src_status,
                        "repaired": bool(rec.get("repaired", False)),
                    }
                )

            ys = np.asarray(y_src, dtype=int)
            yq = np.asarray(y_q4, dtype=int)
            tp = int(np.sum((ys == 1) & (yq == 1)))
            fp_cnt = int(np.sum((ys == 0) & (yq == 1)))
            fn = int(np.sum((ys == 1) & (yq == 0)))
            tn = int(np.sum((ys == 0) & (yq == 0)))
            acc = float(np.mean(ys == yq)) if len(ys) else None
            prec = tp / max(1, tp + fp_cnt) if len(ys) else None
            rec_s = tp / max(1, tp + fn) if len(ys) else None
            f1 = (2 * prec * rec_s / max(1e-12, prec + rec_s)) if (prec is not None and rec_s is not None and (prec + rec_s) > 0) else 0.0

            agreement_rows.append(
                {
                    "query_id": view_qid,
                    "is_primary": view_qid == primary_qid,
                    "op": str(qmeta["op"]),
                    "candidates": len(domain),
                    "source_known": len(ys),
                    "source_unknown_filled": unknown_filled,
                    "unknown_filled_qwen4_pos": unknown_pos,
                    "source_pos_known": int(np.sum(ys == 1)) if len(ys) else 0,
                    "qwen4_pos_known": int(np.sum(yq == 1)) if len(yq) else 0,
                    "qwen4_pos_all": view_pos,
                    "source_sel_known": round(float(np.mean(ys)), 4) if len(ys) else None,
                    "qwen4_sel_known": round(float(np.mean(yq)), 4) if len(yq) else None,
                    "qwen4_sel_all": round(view_pos / len(domain), 4),
                    "agreement": round(acc, 4) if acc is not None else None,
                    "precision": round(prec, 4) if prec is not None else None,
                    "recall": round(rec_s, 4) if rec_s is not None else None,
                    "f1": round(f1, 4) if len(ys) else None,
                    "cohen_kappa": cohen_kappa(ys, yq),
                    "tp": tp,
                    "fp": fp_cnt,
                    "fn": fn,
                    "tn": tn,
                }
            )

    all18_df = pd.DataFrame(all18_rows)
    all18_path = out_dir / "e11_qwen4_labels_all18.parquet"
    all18_df.to_parquet(all18_path, index=False)

    # Complementary & conjunction self-consistency checks
    consistency = {}
    for name, q1, q2 in [
        ("movie_pos_vs_neg_sf1000", "movie_positive_sf1000", "movie_negative_sf1000"),
        ("fever_sup_vs_ref_sf1000", "fever_supports_sf1000", "fever_refutes_sf1000"),
    ]:
        m1 = {k: int(v["verdict"]) for k, v in primary_lookup[q1].items()}
        m2 = {k: int(v["verdict"]) for k, v in primary_lookup[q2].items()}
        keys = sorted(m1.keys())
        both_true = sum(1 for k in keys if m1[k] == 1 and m2[k] == 1)
        both_false = sum(1 for k in keys if m1[k] == 0 and m2[k] == 0)
        exact_comp = sum(1 for k in keys if m1[k] + m2[k] == 1)
        consistency[name] = {
            "n": len(keys),
            "exact_complement": exact_comp,
            "both_true": both_true,
            "both_false": both_false,
        }
    # Enron conjunction: entity AND nonnews vs pipeline
    e1 = {k: int(v["verdict"]) for k, v in primary_lookup["enron_entity_sf1000"].items()}
    e2 = {k: int(v["verdict"]) for k, v in primary_lookup["enron_nonnews_sf1000"].items()}
    ep = {k: int(v["verdict"]) for k, v in primary_lookup["enron_pipeline_sf1000"].items()}
    keys = sorted(ep.keys())
    conj_match = sum(1 for k in keys if (e1[k] & e2[k]) == ep[k])
    consistency["enron_conjunction_sf1000"] = {
        "n": len(keys),
        "entity_and_nonnews_equals_pipeline": conj_match,
        "agreement_rate": round(conj_match / len(keys), 4),
    }

    agr_df = pd.DataFrame(agreement_rows)
    agr_csv = out_dir / "e11_agreement_vs_source.csv"
    agr_df.to_csv(agr_csv, index=False)

    agr_json = out_dir / "e11_agreement_vs_source.json"
    agr_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": fp,
        "audit_by_query": audit_by_query,
        "self_consistency": consistency,
        "views": agreement_rows,
    }
    agr_json.write_text(json.dumps(agr_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "stage": "stage1_e11",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": fp,
        "model": str(llm_cfg["model"]),
        "reasoning_effort": str(llm_cfg["reasoning_effort"]),
        "prompt_version": str(cfg.get("prompt_version", PROMPT_VERSION)),
        "complete": True,
        "total_primary_items": len(primary_df),
        "total_derived_18_rows": len(all18_df),
        "files": {
            "e11_qwen4_labels_primary.parquet": sha256_file(primary_path),
            "e11_qwen4_labels_all18.parquet": sha256_file(all18_path),
            "e11_agreement_vs_source.csv": sha256_file(agr_csv),
            "e11_agreement_vs_source.json": sha256_file(agr_json),
        },
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[STAGE 1 BUILT] primary={len(primary_df):,}, all18={len(all18_df):,}, complete=True")
    print(agr_df[agr_df["is_primary"]][["query_id", "candidates", "source_known", "source_unknown_filled", "source_sel_known", "qwen4_sel_known", "agreement", "f1", "cohen_kappa"]].to_string(index=False))
    print("Self-consistency:", json.dumps(consistency, indent=2))


if __name__ == "__main__":
    main()
