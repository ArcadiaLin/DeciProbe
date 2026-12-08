"""Read-only workload loaders for E13 Stage 1 (E11) and Stage 2 (SemCEB 89 queries).

Strictly enforces:
- E11: reads inputs ONLY through `ValidationDataset.iter_inputs()` (never opens labels.parquet).
  Preserves contiguous left-anchor grouping for Join workloads (BioDEX, Rotowire) to maximize RadixCache.
- SemCEB: reads frozen slices & queries_89.jsonl from `experiments/e02-semceb-oracle/data/` read-only.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .prompts import (
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    build_e11_prompt,
    build_semceb_filter_prompt,
    build_semceb_join_prompt,
)

# 9 primary largest slices in E11 (derive all 18 views cleanly via subset containment)
E11_PRIMARY_TO_DERIVED: list[tuple[str, str, str]] = [
    # (primary_query_id, derived_smaller_query_id, slice_group)
    ("movie_positive_sf1000", "movie_positive_sf100", "e11_movie_filter"),
    ("movie_negative_sf1000", "movie_negative_sf100", "e11_movie_filter"),
    ("enron_entity_sf1000", "enron_entity_sf100", "e11_enron_filter"),
    ("enron_nonnews_sf1000", "enron_nonnews_sf100", "e11_enron_filter"),
    ("enron_pipeline_sf1000", "enron_pipeline_sf100", "e11_enron_filter"),
    ("fever_supports_sf1000", "fever_supports_sf100", "e11_fever_filter"),
    ("fever_refutes_sf1000", "fever_refutes_sf100", "e11_fever_filter"),
    ("rotowire_points20_sf728", "rotowire_points20_sf100", "e11_rotowire_join"),
    ("biodex_reaction_sf100", "biodex_reaction_sf10", "e11_biodex_join"),
]

E11_PRIMARY_SLICE_MAP: dict[str, str] = {p: s for p, _, s in E11_PRIMARY_TO_DERIVED}


@dataclass(frozen=True)
class TaskItem:
    left_doc_id: str
    right_doc_id: str
    candidate_id: str
    system_prompt: str
    user_prompt: str


@dataclass(frozen=True)
class QueryJob:
    stage: str          # "stage1_e11" | "stage2_semceb"
    query_id: str       # e.g. "movie_positive_sf1000" or "Q000"
    raw_query_id: Any   # str for E11, int for SemCEB
    slice_name: str     # e.g. "e11_biodex_join" or "filter_products"
    op: str             # "filter" | "join"
    raw_filename: str   # e.g. "movie_positive_sf1000.jsonl" or "Q000.jsonl"
    expected_count: int
    meta: dict[str, Any]


def load_e11_validation_dataset_class(e11_exp_dir: Path):
    """Import ValidationDataset cleanly without polluting caller sys.modules unnecessarily."""
    exp_str = str(e11_exp_dir.resolve())
    if exp_str not in sys.path:
        sys.path.insert(0, exp_str)
    vd_path = e11_exp_dir / "validation_dataset.py"
    spec = importlib.util.spec_from_file_location("e11_validation_dataset_ro", vd_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load ValidationDataset from {vd_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ValidationDataset


def list_e11_jobs(e11_exp_dir: Path, e11_val_root: Path) -> list[QueryJob]:
    VD = load_e11_validation_dataset_class(e11_exp_dir)
    ds = VD(e11_val_root)
    jobs: list[QueryJob] = []
    for primary_qid, _derived_qid, slice_name in E11_PRIMARY_TO_DERIVED:
        qmeta = ds.queries[primary_qid]
        domain = pd.read_parquet(e11_val_root / qmeta["candidate_domain"])
        jobs.append(
            QueryJob(
                stage="stage1_e11",
                query_id=primary_qid,
                raw_query_id=primary_qid,
                slice_name=slice_name,
                op=str(qmeta["op"]),
                raw_filename=f"{primary_qid}.jsonl",
                expected_count=len(domain),
                meta=qmeta,
            )
        )
    return jobs


def materialize_e11_tasks(
    job: QueryJob,
    e11_exp_dir: Path,
    e11_val_root: Path,
) -> list[TaskItem]:
    """Materialize ordered TaskItems strictly via ValidationDataset.iter_inputs() (never touches labels.parquet)."""
    VD = load_e11_validation_dataset_class(e11_exp_dir)
    ds = VD(e11_val_root)
    qmeta = ds.queries[job.query_id]
    domain = pd.read_parquet(e11_val_root / qmeta["candidate_domain"])

    tasks: list[TaskItem] = []
    for dom_row, cand in zip(domain.itertuples(index=False), ds.iter_inputs(job.query_id)):
        cid = str(cand["candidate_id"])
        assert cid == str(dom_row.candidate_id), f"Candidate alignment mismatch: {cid} != {dom_row.candidate_id}"
        l_id = str(dom_row.left_doc_id)
        r_raw = dom_row.right_doc_id
        r_id = "" if (r_raw is None or (isinstance(r_raw, float) and pd.isna(r_raw))) else str(r_raw)
        sys_p, usr_p = build_e11_prompt(qmeta, cand)
        tasks.append(
            TaskItem(
                left_doc_id=l_id,
                right_doc_id=r_id,
                candidate_id=cid,
                system_prompt=sys_p,
                user_prompt=usr_p,
            )
        )
    assert len(tasks) == len(domain), f"Task count mismatch for {job.query_id}: {len(tasks)} != {len(domain)}"
    # Ensure Join tasks are strictly grouped by left_doc_id (preserving original order within each group)
    if job.op == "join":
        first_pos: dict[str, int] = {}
        for idx, t in enumerate(tasks):
            first_pos.setdefault(t.left_doc_id, idx)
        tasks.sort(key=lambda t: first_pos[t.left_doc_id])
    return tasks


def load_semceb_queries(e02_dir: Path) -> list[dict[str, Any]]:
    qpath = e02_dir / "data" / "queries_89.jsonl"
    return [json.loads(ln) for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_semceb_tables(e02_dir: Path) -> dict[str, pd.DataFrame]:
    sdir = e02_dir / "data" / "slices"
    return {p.stem: pd.read_parquet(p) for p in sorted(sdir.glob("*.parquet"))}


def list_semceb_jobs(e02_dir: Path) -> list[QueryJob]:
    queries = load_semceb_queries(e02_dir)
    tables = load_semceb_tables(e02_dir)
    jobs: list[QueryJob] = []
    for q in queries:
        qid_int = int(q["id"])
        qid_str = f"Q{qid_int:03d}"
        l_n = len(tables[q["left_table"]])
        r_n = len(tables[q["right_table"]]) if q.get("right_table") else 1
        jobs.append(
            QueryJob(
                stage="stage2_semceb",
                query_id=qid_str,
                raw_query_id=qid_int,
                slice_name=str(q["slice"]),
                op=str(q["op"]),
                raw_filename=f"{qid_str}.jsonl",
                expected_count=l_n * r_n,
                meta=q,
            )
        )
    return jobs


def materialize_semceb_tasks(
    job: QueryJob,
    tables: dict[str, pd.DataFrame],
) -> list[TaskItem]:
    """Materialize SemCEB tasks using exact E2 prompts and left-anchor-major ordering."""
    q = job.meta
    left_df = tables[q["left_table"]]
    left_rows = left_df.to_dict(orient="records")
    tasks: list[TaskItem] = []

    if job.op == "filter":
        for row in left_rows:
            l_id = str(row["doc_id"])
            tasks.append(
                TaskItem(
                    left_doc_id=l_id,
                    right_doc_id="",
                    candidate_id=l_id,
                    system_prompt=SYSTEM_PROMPT_FILTER,
                    user_prompt=build_semceb_filter_prompt(q, row),
                )
            )
        return tasks

    right_df = tables[q["right_table"]]
    right_rows = right_df.to_dict(orient="records")
    for l_row in left_rows:
        l_id = str(l_row["doc_id"])
        for r_row in right_rows:
            r_id = str(r_row["doc_id"])
            tasks.append(
                TaskItem(
                    left_doc_id=l_id,
                    right_doc_id=r_id,
                    candidate_id=f"{l_id}__{r_id}",
                    system_prompt=SYSTEM_PROMPT_JOIN,
                    user_prompt=build_semceb_join_prompt(q, l_row, r_row),
                )
            )
    return tasks
