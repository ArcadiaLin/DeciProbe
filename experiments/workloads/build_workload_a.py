"""Build Main 4 Workload A (12 sources, 27 predicates) offline on CPU without model calls.

Implements docs/designs/experimental-workloads.md (§1, §4) and workload-audit.md (§3.4):
  1. Verifies SHA-256 digests of all raw source files against sources.json (never touches sealed sets).
  2. Applies pre-sampling, label-blind context-window admission via eval.workload.filter_workload_candidates
     (Filter <= 3,800 tok; Join shared <= 30,000 tok & L_shared + 8 * L_member_max <= 30,400 tok,
     atomic by split_unit) with cross-task token-length caching.
  3. Applies deterministic sampling SHA256('20261218|source|split|canonical_unit_id') for new sources,
     preserving shared candidate order across sibling predicates and Filter/Join pairs.
  4. Extracts CPU-only observable lexical features, fits cal-only 1-D bucket specs, stamps
     multi-scheme ordered groups (single on cal; single + bm25 + keyword_overlap on test) with
     explicit shared_id entity disambiguation, and isolates external ground-truth labels under eval_labels/.
  5. Validates 100% of rendered S0/S1/S2 requests (< 32,768 tokens across all 4 T-Decision-1 tiers)
     via eval.validate_workload_context and optionally emits an acquisition plan & cost estimate.
"""

from __future__ import annotations

import os


def _configure_polite_cpu(max_threads: int = 2) -> None:
    t = str(max(1, int(max_threads)))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[var] = t
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


_configure_polite_cpu(int(os.environ.get("MAIN4_CPU_THREADS", "2")))

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import re
import sqlite3
import sys
import time
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

pa.set_cpu_count(min(2, os.cpu_count() or 2))
pa.set_io_thread_count(2)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.access import guard_sealed
from eval.workload import (
    DEFAULT_CONTEXT_ADMISSION,
    filter_workload_candidates,
    make_token_counter,
    validate_workload_context,
)
from experiments.workloads.schemes import (
    DEFAULT_PAID_FEES,
    DEFAULT_SCHEMES,
    E16_DIR,
    Scheme,
    schemes_from_specs,
)
from system.dm.acquisition.common import file_hash
from system.dm.acquisition.engine import run as acquisition_run
from system.physical.hardware_cost import HardwareCostSurface

HERE = Path(__file__).resolve().parent
SOURCES_LOCK = HERE / "sources.json"
INSTRUCTIONS_YAML = REPO_ROOT / "docs/designs/workload-instructions.yaml"
MATRIX_CSV = REPO_ROOT / "docs/designs/workload-matrix.csv"
DEFAULT_OUTPUT = REPO_ROOT / "runs/main4/workload-a-v1"
DEFAULT_SURFACE = REPO_ROOT / "runs/calibration/hardware-cost-surface-v1"
SEED = 20261218
TIERS = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"]
SEMBENCH_TEST_MOVIE = "ant_man_and_the_wasp_quantumania"


def _load_features_mod():
    spec = importlib.util.spec_from_file_location("main4_dataset_features", HERE / "features.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FEAT = _load_features_mod()


def _unit_rank(source: str, split_tag: str, unit_id: str) -> tuple[bytes, str]:
    return hashlib.sha256(f"{SEED}|{source}|{split_tag}|{unit_id}".encode()).digest(), unit_id


def _group_order_key(cid: str) -> tuple[bytes, str]:
    return hashlib.sha256(f"{SEED}|group_order|{cid}".encode()).digest(), cid


def verify_source_locks(lock_path: Path = SOURCES_LOCK) -> dict[str, Any]:
    spec = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel, expected in spec["sha256"].items():
        p = REPO_ROOT / rel
        guard_sealed(p)
        if not p.exists():
            raise FileNotFoundError(f"missing locked raw source file: {rel}")
        actual = file_hash(p)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
    return spec


def _make_cached_counter() -> tuple[Any, dict[str, int]]:
    raw_counter = make_token_counter()
    raw_batch = getattr(raw_counter, "batch_count", None)
    cache: dict[str, int] = {}

    def count(text: str) -> int:
        if not text:
            return 0
        v = cache.get(text)
        if v is None:
            v = cache[text] = raw_counter(text)
        return v

    def batch_count(texts: list[str]) -> list[int]:
        missing = [t for t in dict.fromkeys(texts) if t and t not in cache]
        if missing:
            if callable(raw_batch):
                for t_str, n_tok in zip(missing, raw_batch(missing), strict=True):
                    cache[t_str] = int(n_tok)
            else:
                for t_str in missing:
                    cache[t_str] = raw_counter(t_str)
        return [0 if not t else cache[t] for t in texts]

    count.batch_count = batch_count  # type: ignore[attr-defined]
    return count, cache


def _load_e16_bge_map(task: str) -> dict[str, float]:
    fpath = REPO_ROOT / E16_DIR / "features" / f"{task}.parquet"
    if not fpath.exists():
        return {}
    tab = pq.read_table(fpath, columns=["candidate_id", "bge_m3_cos"])
    return {
        str(cid): float(val)
        for cid, val in zip(
            tab.column("candidate_id").to_pylist(),
            tab.column("bge_m3_cos").to_pylist(),
            strict=True,
        )
        if val is not None and math.isfinite(float(val))
    }


def _admit_split(
    rows: list[dict[str, Any]],
    *,
    task_id: str,
    counter,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    res = filter_workload_candidates(rows, task_id=task_id, token_counter=counter)
    return res.admitted, res.summary


# ---------------------------------------------------------------------------
# Per-source raw candidate builders (before feature extraction & bucketing)
# Each row carries:
#   candidate_id, split ('cal'|'test'), source_candidate_key, <split_unit>,
#   shared_id (for join), inputs, label (0|1), optional bge_m3_cos
# ---------------------------------------------------------------------------


def _build_e16_reuse_and_esci(counter) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    items_dir = REPO_ROOT / E16_DIR / "sample_manifest/items"
    tasks_out: dict[str, list[dict]] = {}
    adm_out: dict[str, dict] = {}

    def read_e16(task_file: str, unit_col: str, *, is_biodex: bool = False) -> list[dict]:
        cols = [
            "candidate_id",
            "source_candidate_key",
            "group_id",
            "split",
            "left_doc_id",
            "right_doc_id",
            "label",
            "inputs_json",
        ]
        if task_file == "esci_exact":
            cols.append("source_label_raw")
        filters = [("nested_slice", "in", ["100", "250"])] if is_biodex else None
        tab = pq.read_table(items_dir / f"{task_file}.parquet", columns=cols, filters=filters)
        bge = _load_e16_bge_map(task_file)
        out = []
        for r in tab.to_pylist():
            if r["split"] not in ("cal", "test"):
                continue
            if r["label"] is None:
                raise ValueError(f"missing external label in {task_file}: {r['candidate_id']}")
            cid = str(r["candidate_id"])
            rec = {
                "candidate_id": cid,
                "split": str(r["split"]),
                "source_candidate_key": str(r["source_candidate_key"]),
                unit_col: str(
                    r["group_id"]
                    if is_biodex or task_file.startswith("esci")
                    else r["candidate_id"]
                ),
                "inputs": json.loads(r["inputs_json"]),
                "label": int(r["label"]),
                "_raw": r,
            }
            if cid in bge:
                rec["bge_m3_cos"] = bge[cid]
            out.append(rec)
        return out

    for tid, ukey in (
        ("movie_positive", "review"),
        ("movie_negative", "review"),
        ("fever_supports", "claim"),
        ("fever_refutes", "claim"),
        ("enron_entity", "email"),
        ("enron_pipeline", "email"),
    ):
        raw = read_e16(tid, ukey)
        for r in raw:
            r.pop("_raw", None)
        adm_cal, s_cal = _admit_split(
            [r for r in raw if r["split"] == "cal"], task_id=tid, counter=counter
        )
        adm_test, s_test = _admit_split(
            [r for r in raw if r["split"] == "test"], task_id=tid, counter=counter
        )
        tasks_out[tid] = adm_cal + adm_test
        adm_out[tid] = {"cal": s_cal, "test": s_test}

    # BioDEX (125 cal articles + 125 test articles x 100 reactions)
    bio_raw = read_e16("biodex_reaction", "pmid", is_biodex=True)
    for r in bio_raw:
        raw_r = r.pop("_raw")
        r["shared_id"] = str(raw_r["group_id"])
    b_cal, sb_cal = _admit_split(
        [r for r in bio_raw if r["split"] == "cal"], task_id="biodex_reaction", counter=counter
    )
    b_test, sb_test = _admit_split(
        [r for r in bio_raw if r["split"] == "test"], task_id="biodex_reaction", counter=counter
    )
    tasks_out["biodex_reaction"] = b_cal + b_test
    adm_out["biodex_reaction"] = {"cal": sb_cal, "test": sb_test}

    # ESCI 4 predicates sharing identical candidates, splits, and query_id fanouts
    esci_raw = read_e16("esci_exact", "query_id")
    raw_tags = {}
    for r in esci_raw:
        raw_r = r.pop("_raw")
        tag = str(raw_r["source_label_raw"])
        if tag not in {"E", "S", "C", "I"}:
            raise ValueError(f"unexpected ESCI source_label_raw={tag!r}")
        raw_tags[r["candidate_id"]] = tag
        r["query_id"] = str(raw_r["left_doc_id"] or raw_r["group_id"])
        r["shared_id"] = r["query_id"]
    e_cal, se_cal = _admit_split(
        [r for r in esci_raw if r["split"] == "cal"], task_id="esci_exact", counter=counter
    )
    e_test, se_test = _admit_split(
        [r for r in esci_raw if r["split"] == "test"], task_id="esci_exact", counter=counter
    )
    esci_adm = e_cal + e_test
    for tid, target_tag in (
        ("esci_exact", "E"),
        ("esci_substitute", "S"),
        ("esci_complement", "C"),
        ("esci_irrelevant", "I"),
    ):
        tasks_out[tid] = [
            {**r, "label": int(raw_tags[r["candidate_id"]] == target_tag)} for r in esci_adm
        ]
        adm_out[tid] = {"cal": {**se_cal, "task_id": tid}, "test": {**se_test, "task_id": tid}}

    return tasks_out, adm_out


def _build_sembench_movie(counter) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    folder = REPO_ROOT / "references/datasets/sembench-movie/files/movie"
    with (folder / "data/sf_2000/Reviews.csv").open(encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    movies: dict[str, dict[int, tuple[str, str]]] = defaultdict(dict)
    for row in csv_rows:
        rid = int(row["reviewId"])
        val = (row["reviewText"], row["scoreSentiment"])
        if not val[0].strip() or val[1] not in {"POSITIVE", "NEGATIVE"}:
            raise ValueError(f"invalid SemBench review {rid}")
        if movies[row["id"]].setdefault(rid, val) != val:
            raise ValueError(f"conflicting reviewId {rid}")

    # Re-verify official SQL answers
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE Reviews(id TEXT, reviewId INTEGER, scoreSentiment TEXT)")
        db.executemany("INSERT INTO Reviews VALUES(:id,:reviewId,:scoreSentiment)", csv_rows)
        truth = {}
        for q in ("Q5", "Q6", "Q7"):
            sql = (folder / "query/gold_sql" / f"{q}.sql").read_text(encoding="utf-8")
            truth[q] = {(m, min(a, b), max(a, b)) for m, a, b in db.execute(sql)}
        if truth["Q6"] != truth["Q7"]:
            raise ValueError("SemBench Q6 and Q7 SQL sets differ")
    finally:
        db.close()

    def make_pairs(film_ids: list[str], split: str) -> list[dict]:
        rows = []
        for fid in film_ids:
            revs = movies[fid]
            for left, right in combinations(sorted(revs), 2):
                tl, sl = revs[left]
                tr, sr = revs[right]
                same = sl == sr
                if split == "test":
                    key3 = (fid, left, right)
                    if (key3 in truth["Q5"]) != same or (key3 in truth["Q6"]) != (not same):
                        raise ValueError(f"SQL mismatch on {key3}")
                cid = f"{fid}:{left}:{right}"
                rows.append(
                    {
                        "candidate_id": cid,
                        "split": split,
                        "source_candidate_key": f"{fid}:{left}::{fid}:{right}",
                        "film": fid,
                        "shared_id": f"{fid}:{left}",
                        "inputs": {"a": {"review_text": tl}, "b": {"review_text": tr}},
                        "label": int(same),
                    }
                )
        return rows

    cal_pool_films = sorted(
        set(movies) - {SEMBENCH_TEST_MOVIE, "taken_3"},
        key=lambda fid: _unit_rank("movie", "cal", fid),
    )
    cal_rows: list[dict] = []
    n_films_checked = 0
    n_films_excluded = 0
    for fid in cal_pool_films:
        n_films_checked += 1
        film_pairs = make_pairs([fid], "cal")
        adm_film, _ = _admit_split(film_pairs, task_id="movie_same", counter=counter)
        if len(adm_film) == len(film_pairs):
            cal_rows.extend(adm_film)
            if len(cal_rows) >= 5000:
                break
        else:
            n_films_excluded += 1
    if len(cal_rows) < 5000:
        raise ValueError(f"insufficient SemBench Movie cal pairs: {len(cal_rows)}")
    s_cal = {
        "op": "join",
        "task_id": "movie_same",
        "split_unit": "film",
        "n_units_checked": n_films_checked,
        "n_units_excluded": n_films_excluded,
        "n_admitted": len(cal_rows),
    }
    test_rows, s_test = _admit_split(
        make_pairs([SEMBENCH_TEST_MOVIE], "test"), task_id="movie_same", counter=counter
    )
    if len(test_rows) != 8128:
        raise ValueError(f"expected 8128 SemBench Movie test pairs, got {len(test_rows)}")

    same_all = cal_rows + test_rows
    opp_all = [{**r, "label": 1 - int(r["label"])} for r in same_all]
    return (
        {"movie_same": same_all, "movie_opposite": opp_all},
        {
            "movie_same": {"cal": {**s_cal, "n_sampled": len(cal_rows)}, "test": s_test},
            "movie_opposite": {
                "cal": {**s_cal, "task_id": "movie_opposite", "n_sampled": len(cal_rows)},
                "test": {**s_test, "task_id": "movie_opposite"},
            },
        },
    )


def _build_ag_news(counter) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    wroot = REPO_ROOT / "references/datasets/workload-profile"

    def load_ag(fn: str, tag: str) -> list[dict]:
        out = []
        with (wroot / fn).open(encoding="utf-8", newline="") as f:
            for idx, (cat, title, body) in enumerate(csv.reader(f)):
                if cat not in {"1", "2", "3", "4"}:
                    raise ValueError(f"invalid AG News category {cat!r}")
                uid = f"ag_{tag}_{idx:06d}"
                out.append(
                    {
                        "candidate_id": uid,
                        "split": "test" if tag == "test" else "cal",
                        "source_candidate_key": uid,
                        "news": uid,
                        "inputs": {"a": {"title": title, "body": body}},
                        "label": int(cat == "3"),
                    }
                )
        return out

    adm_tr, s_tr = _admit_split(
        load_ag("ag_train.csv", "train"), task_id="ag_business", counter=counter
    )
    # Reserve disjoint 100k prefix for Scale Workload C (experimental-workloads.md §3); sample 5,000 cal from remaining 20k.
    ordered_tr = sorted(adm_tr, key=lambda r: _unit_rank("ag_news", "scale_pool", r["news"]))
    cal_dev_pool = ordered_tr[100000:] if len(ordered_tr) >= 105000 else ordered_tr
    cal_rows = sorted(cal_dev_pool, key=lambda r: _unit_rank("ag_news", "cal", r["news"]))[:5000]
    adm_te, s_te = _admit_split(
        load_ag("ag_test.csv", "test"), task_id="ag_business", counter=counter
    )
    return (
        {"ag_business": cal_rows + adm_te},
        {"ag_business": {"cal": {**s_tr, "n_sampled": len(cal_rows)}, "test": s_te}},
    )


def _build_goemotions(counter) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    wroot = REPO_ROOT / "references/datasets/workload-profile"
    emotions = (wroot / "emotions.txt").read_text(encoding="utf-8").splitlines()
    if len(emotions) != 28:
        raise ValueError(f"expected 28 GoEmotions labels, got {len(emotions)}")
    idx_grat = emotions.index("gratitude")
    idx_grief = emotions.index("grief")

    def load_tsv(fn: str, split: str) -> tuple[list[dict], dict[str, set[int]]]:
        rows = []
        label_sets: dict[str, set[int]] = {}
        with (wroot / fn).open(encoding="utf-8") as f:
            for line in f:
                text, y_str, cid = line.rstrip("\n").split("\t")
                ys = {int(x) for x in y_str.split(",") if x.strip() != ""}
                if not ys or any(x < 0 or x >= 28 for x in ys):
                    raise ValueError(f"invalid GoEmotions label {y_str!r} for {cid}")
                uid = f"go_{split}_{cid}"
                label_sets[uid] = ys
                rows.append(
                    {
                        "candidate_id": uid,
                        "split": split,
                        "source_candidate_key": cid,
                        "comment": uid,
                        "inputs": {"a": {"comment": text}},
                        "label": int(idx_grat in ys),
                    }
                )
        return rows, label_sets

    tr_raw, tr_ys = load_tsv("go_train.tsv", "cal")
    te_raw, te_ys = load_tsv("go_test.tsv", "test")
    adm_tr, s_tr = _admit_split(tr_raw, task_id="go_gratitude", counter=counter)
    adm_te, s_te = _admit_split(te_raw, task_id="go_gratitude", counter=counter)

    ord_tr = sorted(
        adm_tr, key=lambda r: _unit_rank("goemotions", "cal", r["source_candidate_key"])
    )
    ord_te = sorted(
        adm_te, key=lambda r: _unit_rank("goemotions", "test", r["source_candidate_key"])
    )

    cal_5k = ord_tr[:5000]
    grat_rows = cal_5k + ord_te
    all_ys = tr_ys | te_ys
    grief_rows = [{**r, "label": int(idx_grief in all_ys[r["candidate_id"]])} for r in grat_rows]

    # Join: test 400 comments x 28 emotions = 11,200; cal ceil(5000/28)=179 comments x 28 = 5,012
    n_cal_join_units = math.ceil(5000 / len(emotions))

    def expand_join(base_rows: list[dict]) -> list[dict]:
        out = []
        for r in base_rows:
            ys = all_ys[r["candidate_id"]]
            txt = r["inputs"]["a"]["comment"]
            src_id = r["source_candidate_key"]
            for e_idx, em in enumerate(emotions):
                pid = f"{r['candidate_id']}::e{e_idx:02d}"
                out.append(
                    {
                        "candidate_id": pid,
                        "split": r["split"],
                        "source_candidate_key": f"{src_id}::{em}",
                        "comment": r["comment"],
                        "shared_id": r["comment"],
                        "inputs": {"a": {"comment": txt}, "b": {"emotion": em}},
                        "label": int(e_idx in ys),
                    }
                )
        return out

    join_cal, sj_cal = _admit_split(
        expand_join(ord_tr[:n_cal_join_units]), task_id="go_emotion", counter=counter
    )
    join_te, sj_te = _admit_split(expand_join(ord_te[:400]), task_id="go_emotion", counter=counter)
    return (
        {
            "go_gratitude": grat_rows,
            "go_grief": grief_rows,
            "go_emotion": join_cal + join_te,
        },
        {
            "go_gratitude": {"cal": {**s_tr, "n_sampled": len(cal_5k)}, "test": s_te},
            "go_grief": {
                "cal": {**s_tr, "task_id": "go_grief", "n_sampled": len(cal_5k)},
                "test": {**s_te, "task_id": "go_grief"},
            },
            "go_emotion": {"cal": sj_cal, "test": sj_te},
        },
    )


def _build_banking77(counter) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    wroot = REPO_ROOT / "references/datasets/workload-profile"
    cats: list[str] = json.loads((wroot / "categories.json").read_text(encoding="utf-8"))
    if len(cats) != 77:
        raise ValueError(f"expected 77 BANKING77 categories, got {len(cats)}")

    def read_utterances(fn: str, tag: str) -> list[tuple[str, str, str]]:
        out = []
        with (wroot / fn).open(encoding="utf-8", newline="") as f:
            for idx, r in enumerate(csv.DictReader(f)):
                cat = r["category"]
                if cat not in cats:
                    raise ValueError(f"unknown BANKING77 category {cat!r}")
                out.append((f"bank_{tag}_{idx:05d}", r["text"], cat))
        return out

    tr_utts = read_utterances("bank_train.csv", "train")
    te_utts = read_utterances("bank_test.csv", "test")
    # Hold out 20% of train as dev (no official dev split, experimental-workloads.md §4.1)
    tr_ranked = sorted(tr_utts, key=lambda u: _unit_rank("banking77", "dev_holdout", u[0]))
    n_dev = len(tr_ranked) // 5
    cal_utts_pool = sorted(tr_ranked[n_dev:], key=lambda u: _unit_rank("banking77", "cal", u[0]))
    te_utts_ord = sorted(te_utts, key=lambda u: _unit_rank("banking77", "test", u[0]))

    def expand(utts: list[tuple[str, str, str]], split: str) -> list[dict]:
        rows = []
        for uid, text, true_cat in utts:
            for c_idx, cat in enumerate(cats):
                intent_str = cat.replace("_", " ")
                rows.append(
                    {
                        "candidate_id": f"{uid}::i{c_idx:02d}",
                        "split": split,
                        "source_candidate_key": f"{uid}::{cat}",
                        "utterance": uid,
                        "shared_id": uid,
                        "inputs": {"a": {"request": text}, "b": {"intent": intent_str}},
                        "label": int(true_cat == cat),
                    }
                )
        return rows

    # Filter utterances by context admission on a small oversampled prefix, then take exact target units
    n_cal_units = math.ceil(5000 / len(cats))  # 65 utterances x 77 = 5,005 pairs
    cal_cand, s_cal = _admit_split(
        expand(cal_utts_pool[: n_cal_units + 10], "cal"), task_id="bank_intent", counter=counter
    )
    te_cand, s_te = _admit_split(
        expand(te_utts_ord[:210], "test"), task_id="bank_intent", counter=counter
    )

    def take_units(rows: list[dict], target_units: int) -> list[dict]:
        seen_u: list[str] = []
        seen_set: set[str] = set()
        for r in rows:
            u = r["utterance"]
            if u not in seen_set:
                if len(seen_u) >= target_units:
                    continue
                seen_set.add(u)
                seen_u.append(u)
        if len(seen_u) != target_units:
            raise ValueError(
                f"insufficient admitted BANKING77 units: {len(seen_u)} < {target_units}"
            )
        return [r for r in rows if r["utterance"] in seen_set]

    cal_rows = take_units(cal_cand, n_cal_units)
    te_rows = take_units(te_cand, 200)
    return (
        {"bank_intent": cal_rows + te_rows},
        {
            "bank_intent": {
                "cal": {**s_cal, "n_sampled": len(cal_rows)},
                "test": {**s_te, "n_sampled": len(te_rows)},
            }
        },
    )


def _build_multi_eurlex(counter) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    wroot = REPO_ROOT / "references/datasets/workload-profile"
    desc = json.loads((wroot / "eurovoc_descriptors.json").read_text(encoding="utf-8"))
    level1_ids = [str(i) for i in range(100142, 100163)]
    topics = [(i, str(desc[i]["en"])) for i in level1_ids]

    def load_en_laws(
        zf: zipfile.ZipFile, member: str, split: str
    ) -> tuple[list[dict], dict[str, set[str]]]:
        rows = []
        concepts: dict[str, set[str]] = {}
        with zf.open(member) as f:
            for raw in f:
                if b'"en":' not in raw and b'"en" :' not in raw:
                    continue
                rec = json.loads(raw)
                en_txt = rec.get("text", {}).get("en")
                if not en_txt:
                    continue
                celex = str(rec["celex_id"])
                lvl1 = {str(x) for x in rec["eurovoc_concepts"]["level_1"]}
                if not lvl1 <= set(level1_ids):
                    raise ValueError(
                        f"unexpected EUROVOC level_1 concept in {celex}: {lvl1 - set(level1_ids)}"
                    )
                cid = f"eur_{split}_{celex}"
                concepts[cid] = lvl1
                rows.append(
                    {
                        "candidate_id": cid,
                        "split": split,
                        "source_candidate_key": celex,
                        "celex_id": celex,
                        "inputs": {"a": {"law": en_txt}},
                        "label": int("100159" in lvl1),
                    }
                )
        return rows, concepts

    with zipfile.ZipFile(wroot / "multi_eurlex_translated.zip") as zf:
        tr_raw, tr_concepts = load_en_laws(zf, "train.jsonl", "cal")
        te_raw, te_concepts = load_en_laws(zf, "test.jsonl", "test")

    all_concepts = tr_concepts | te_concepts
    adm_tr, s_tr = _admit_split(tr_raw, task_id="eurlex_100159", counter=counter)
    adm_te, s_te = _admit_split(te_raw, task_id="eurlex_100159", counter=counter)

    ord_tr = sorted(adm_tr, key=lambda r: _unit_rank("multi_eurlex", "cal", r["celex_id"]))
    ord_te = sorted(adm_te, key=lambda r: _unit_rank("multi_eurlex", "test", r["celex_id"]))

    if len(ord_tr) < 2000 or len(ord_te) < 2000:
        raise ValueError(
            f"MultiEURLEX admitted laws below 2,000 target: cal={len(ord_tr)}, test={len(ord_te)}"
        )

    cal_2k = ord_tr[:2000]
    te_2k = ord_te[:2000]
    tasks_out: dict[str, list[dict]] = {}
    adm_out: dict[str, dict] = {}
    for code in ("100159", "100148", "100147", "100156"):
        tid = f"eurlex_{code}"
        tasks_out[tid] = [
            {**r, "label": int(code in all_concepts[r["candidate_id"]])} for r in (cal_2k + te_2k)
        ]
        adm_out[tid] = {
            "cal": {**s_tr, "task_id": tid, "n_sampled": len(cal_2k)},
            "test": {**s_te, "task_id": tid, "n_sampled": len(te_2k)},
        }

    # Join: first 500 test laws (shared prefix with 2,000 filter laws!) x 21 level-1 topics = 10,500
    # Cal: ceil(5000 / 21) = 239 cal laws x 21 topics = 5,019
    n_cal_laws = math.ceil(5000 / len(topics))

    def expand_eur_join(laws: list[dict]) -> list[dict]:
        out = []
        for r in laws:
            lvl1 = all_concepts[r["candidate_id"]]
            law_txt = r["inputs"]["a"]["law"]
            celex = r["celex_id"]
            for code, topic_name in topics:
                out.append(
                    {
                        "candidate_id": f"{r['candidate_id']}::{code}",
                        "split": r["split"],
                        "source_candidate_key": f"{celex}::{code}",
                        "celex_id": celex,
                        "shared_id": celex,
                        "inputs": {"a": {"law": law_txt}, "b": {"topic": topic_name}},
                        "label": int(code in lvl1),
                    }
                )
        return out

    j_cal, sj_cal = _admit_split(
        expand_eur_join(ord_tr[:n_cal_laws]), task_id="eurlex_topic", counter=counter
    )
    j_te, sj_te = _admit_split(
        expand_eur_join(ord_te[:500]), task_id="eurlex_topic", counter=counter
    )
    tasks_out["eurlex_topic"] = j_cal + j_te
    adm_out["eurlex_topic"] = {"cal": sj_cal, "test": sj_te}
    return tasks_out, adm_out


def _build_deepmatcher(counter) -> tuple[dict[str, list[dict]], dict[str, dict], dict[str, dict]]:
    wroot = REPO_ROOT / "references/datasets/workload-profile"
    tasks_out: dict[str, list[dict]] = {}
    adm_out: dict[str, dict] = {}
    overlap_audit: dict[str, dict] = {}

    specs = [
        ("amazon_google", "amz.zip", ("title", "manufacturer", "price")),
        ("dblp_scholar", "dblp.zip", ("title", "authors", "venue", "year")),
    ]
    for tid, zname, fields in specs:
        with zipfile.ZipFile(wroot / zname) as zf:

            def read_tab(suffix: str, _zf=zf) -> list[dict[str, str]]:
                member = next(n for n in _zf.namelist() if n.endswith(suffix))
                return list(
                    csv.DictReader(io.TextIOWrapper(_zf.open(member), encoding="utf-8-sig"))
                )

            tab_a = {
                str(r["id"]): {k: str(r.get(k, "") or "") for k in fields}
                for r in read_tab("tableA.csv")
            }
            tab_b = {
                str(r["id"]): {k: str(r.get(k, "") or "") for k in fields}
                for r in read_tab("tableB.csv")
            }

            def build_pairs(split_csv: str, split: str, _a=tab_a, _b=tab_b, _tid=tid) -> list[dict]:
                out = []
                for idx, r in enumerate(read_tab(split_csv)):
                    lid, rid = str(r["ltable_id"]), str(r["rtable_id"])
                    if r["label"] not in {"0", "1"}:
                        raise ValueError(f"invalid label in {_tid} {split_csv}: {r['label']!r}")
                    pid = f"{_tid}_{split}_{idx:05d}_{lid}_{rid}"
                    out.append(
                        {
                            "candidate_id": pid,
                            "split": split,
                            "source_candidate_key": f"{lid}::{rid}",
                            "official_pair_split": pid,
                            "shared_id": f"{split}:{lid}",
                            "_lid": lid,
                            "_rid": rid,
                            "inputs": {"a": _a[lid], "b": _b[rid]},
                            "label": int(r["label"]),
                        }
                    )
                return out

            tr_raw = build_pairs("train.csv", "cal")
            te_raw = build_pairs("test.csv", "test")

        adm_tr, s_tr = _admit_split(tr_raw, task_id=tid, counter=counter)
        adm_te, s_te = _admit_split(te_raw, task_id=tid, counter=counter)
        cal_target = min(len(adm_te), 5000)
        cal_rows = sorted(adm_tr, key=lambda r: _unit_rank(tid, "cal", r["source_candidate_key"]))[
            :cal_target
        ]

        # Report single-side entity overlap across official train(cal)/test splits (experimental-workloads.md §4.1)
        cal_l = {r.pop("_lid") for r in cal_rows}
        cal_r = {r.pop("_rid") for r in cal_rows}
        for r in adm_tr:
            r.pop("_lid", None)
            r.pop("_rid", None)
        te_l = {r.pop("_lid") for r in adm_te}
        te_r = {r.pop("_rid") for r in adm_te}
        overlap_audit[tid] = {
            "cal_left_entities": len(cal_l),
            "test_left_entities": len(te_l),
            "shared_left_entities": len(cal_l & te_l),
            "cal_right_entities": len(cal_r),
            "test_right_entities": len(te_r),
            "shared_right_entities": len(cal_r & te_r),
        }
        tasks_out[tid] = cal_rows + adm_te
        adm_out[tid] = {"cal": {**s_tr, "n_sampled": len(cal_rows)}, "test": s_te}

    return tasks_out, adm_out, overlap_audit


def _normalize_pmid(raw: str) -> str:
    """Canonicalize PMID strings (e.g. 'biodex_pmid_33776015' -> '33776015') and enforce digits."""
    s = re.sub(r"^(?:biodex_)?pmid[_:]?", "", str(raw).strip(), flags=re.IGNORECASE)
    if not s or not s.isdigit():
        raise ValueError(f"expected numeric PMID after prefix normalization, got {raw!r} -> {s!r}")
    return s


def _build_pubmedqa(
    counter, biodex_pmids: set[str]
) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    pub = REPO_ROOT / "references/datasets/pubmedqa/data"
    test_keys = set(json.load((pub / "test_ground_truth.json").open(encoding="utf-8")))
    data = json.load((pub / "ori_pqal.json").open(encoding="utf-8"))
    norm_biodex = {_normalize_pmid(x) for x in biodex_pmids}
    norm_pqa = {_normalize_pmid(k) for k in data}
    pmid_overlap = norm_pqa & norm_biodex
    if pmid_overlap:
        raise ValueError(f"PubMedQA PMIDs overlap BioDEX: {sorted(pmid_overlap)[:5]}")

    cal_raw, te_raw = [], []
    for pmid in sorted(data):
        v = data[pmid]
        dec = v.get("final_decision")
        if dec not in {"yes", "no", "maybe"}:
            raise ValueError(f"invalid PubMedQA final_decision {dec!r} for {pmid}")
        split = "test" if pmid in test_keys else "cal"
        rec = {
            "candidate_id": f"pqa_{pmid}",
            "split": split,
            "source_candidate_key": str(pmid),
            "pmid": str(pmid),
            "inputs": {
                "a": {
                    "question": str(v["QUESTION"]),
                    "evidence": " ".join(str(x) for x in v["CONTEXTS"]),
                }
            },
            "label": int(dec == "yes"),
            "_dec": dec,
        }
        (te_raw if split == "test" else cal_raw).append(rec)

    decs = {r["candidate_id"]: r.pop("_dec") for r in (*cal_raw, *te_raw)}
    adm_cal, s_cal = _admit_split(cal_raw, task_id="pqa_yes", counter=counter)
    adm_te, s_te = _admit_split(te_raw, task_id="pqa_yes", counter=counter)
    yes_all = adm_cal + adm_te
    maybe_all = [{**r, "label": int(decs[r["candidate_id"]] == "maybe")} for r in yes_all]
    return (
        {"pqa_yes": yes_all, "pqa_maybe": maybe_all},
        {
            "pqa_yes": {"cal": s_cal, "test": s_te},
            "pqa_maybe": {
                "cal": {**s_cal, "task_id": "pqa_maybe"},
                "test": {**s_te, "task_id": "pqa_maybe"},
            },
        },
    )


# ---------------------------------------------------------------------------
# End-to-end Workload A construction, context validation & acquisition plan
# ---------------------------------------------------------------------------


def build_workload_a(
    out_dir: Path = DEFAULT_OUTPUT,
    *,
    validate_context: bool = True,
    plan_requests: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    guard_sealed(out_dir)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(
            f"output directory already exists: {out_dir} (pass --overwrite to rebuild)"
        )
    lock_spec = verify_source_locks()
    registry = yaml.safe_load(INSTRUCTIONS_YAML.read_text(encoding="utf-8"))
    matrix_rows = {r["id"]: r for r in csv.DictReader(MATRIX_CSV.open(encoding="utf-8"))}
    ordered_task_ids = list(matrix_rows)
    if len(ordered_task_ids) != 27:
        raise ValueError(f"expected 27 tasks in workload-matrix.csv, got {len(ordered_task_ids)}")

    counter, tok_cache = _make_cached_counter()
    ts = time.perf_counter()
    print("[1/5] Loading raw sources & applying pre-sampling context admission ...", flush=True)
    all_tasks: dict[str, list[dict]] = {}
    all_adm: dict[str, dict] = {}

    t_e16, a_e16 = _build_e16_reuse_and_esci(counter)
    all_tasks.update(t_e16)
    all_adm.update(a_e16)
    print(f"      + E16 reuse + ESCI ({time.perf_counter() - ts:.1f}s)", flush=True)

    biodex_pmids = {str(r["pmid"]) for r in all_tasks["biodex_reaction"]}

    for label, builder in (
        ("SemBench Movie", _build_sembench_movie),
        ("AG News", _build_ag_news),
        ("GoEmotions", _build_goemotions),
        ("BANKING77", _build_banking77),
        ("MultiEURLEX", _build_multi_eurlex),
    ):
        t_b0 = time.perf_counter()
        t_part, a_part = builder(counter)
        all_tasks.update(t_part)
        all_adm.update(a_part)
        print(f"      + {label} ({time.perf_counter() - t_b0:.1f}s)", flush=True)

    t_b0 = time.perf_counter()
    t_dm, a_dm, dm_overlap = _build_deepmatcher(counter)
    all_tasks.update(t_dm)
    all_adm.update(a_dm)

    t_pqa, a_pqa = _build_pubmedqa(counter, biodex_pmids)
    all_tasks.update(t_pqa)
    all_adm.update(a_pqa)
    print(f"      + DeepMatcher + PubMedQA ({time.perf_counter() - t_b0:.1f}s)", flush=True)

    if set(all_tasks) != set(ordered_task_ids):
        raise AssertionError(f"task mismatch: {set(all_tasks) ^ set(ordered_task_ids)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("inputs", "features", "eval_labels"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    print(
        "[2/5] Computing deduplicated CPU lexical features & cal-only 1-D bucket definitions ...",
        flush=True,
    )
    # Reuse identical lexical feature computations ONLY across tasks with identical candidate_id domain
    shared_feature_leader = {
        "esci_substitute": "esci_exact",
        "esci_complement": "esci_exact",
        "esci_irrelevant": "esci_exact",
        "movie_opposite": "movie_same",
    }
    feat_cache: dict[str, list[dict[str, Any]]] = {}
    bucket_defs: dict[str, dict[str, Any]] = {}
    tasks_meta: dict[str, dict[str, Any]] = {}
    paid_fees: dict[str, float] = {}
    acq_task_specs: list[dict[str, Any]] = []
    task_stats: dict[str, dict[str, Any]] = {}

    t_f0 = time.perf_counter()
    for tid in ordered_task_ids:
        rows = all_tasks[tid]
        t_reg = registry["tasks"][tid]
        d_reg = registry["datasets"][t_reg["input"]]
        op = str(d_reg["op"])
        unit_key = str(d_reg["split_unit"])
        pred_ver = "proposed" if "proposed" in t_reg["predicates"] else "profile"
        predicate = str(t_reg["predicates"][pred_ver])
        source_name = str(matrix_rows[tid]["source"])

        leader = shared_feature_leader.get(tid)
        if leader is not None and leader in feat_cache:
            feat_rows = [dict(r) for r in feat_cache[leader]]
        else:
            feat_rows = FEAT.compute_free_features(tid, rows)
        feat_cache[tid] = feat_rows

        unit_by_cid = {str(r["candidate_id"]): str(r[unit_key]) for r in rows}
        if leader is not None and leader in bucket_defs:
            specs = bucket_defs[leader]
        else:
            specs = FEAT.fit_task_bucket_specs(feat_rows, unit_by_cid)
        bucket_defs[tid] = specs

        # Persist label-free features parquet for System V2
        pq.write_table(pa.Table.from_pylist(feat_rows), out_dir / "features" / f"{tid}.parquet")

        if any("bge_m3_cos" in r for r in feat_rows):
            base_fee_task = "esci_exact" if tid.startswith("esci_") else tid
            if base_fee_task in DEFAULT_PAID_FEES:
                paid_fees[tid] = float(DEFAULT_PAID_FEES[base_fee_task])

        # Persist strictly separated offline evaluation labels (never read by system/)
        label_rows = [
            {
                "candidate_id": str(r["candidate_id"]),
                "split": str(r["split"]),
                "source_candidate_key": str(r["source_candidate_key"]),
                "split_unit": str(r[unit_key]),
                "label": int(r["label"]),
            }
            for r in rows
        ]
        pq.write_table(pa.Table.from_pylist(label_rows), out_dir / "eval_labels" / f"{tid}.parquet")

        # Resolve test schemes for group stamping:
        #   * cal: single::all
        #   * test: single + free lexical schemes, PLUS paid bge_m3_cos__quantile__k4 on the 11 tasks
        #     carrying positive BGE-M3 fees (kept locked by Engine._unlock_groups unless B_part pays in full).
        v2_specs = {
            name: {
                "feature": sp["feat_name"],
                "zero": bool(sp["has_zero_bucket"]),
                "edges": [float(e) for e in sp["edges"]],
            }
            for name, sp in specs.items()
            if sp.get("kind") == "1d"
        }
        scheme_names = (
            (*DEFAULT_SCHEMES, "bge_m3_cos__quantile__k4")
            if tid in paid_fees and "bge_m3_cos__quantile__k4" in v2_specs
            else DEFAULT_SCHEMES
        )
        test_schemes: list[Scheme] = schemes_from_specs(v2_specs, scheme_names)
        free_schemes: list[Scheme] = [s for s in test_schemes if not s.paid]
        paid_schemes: list[Scheme] = [s for s in test_schemes if s.paid]
        feat_by_cid = {str(r["candidate_id"]): r for r in feat_rows}

        # Sort candidates deterministically by seeded ID hash (separating group assembly from scan direction)
        ordered_rows = sorted(rows, key=lambda r: _group_order_key(str(r["candidate_id"])))
        inp_path = out_dir / "inputs" / f"{tid}.jsonl"
        with inp_path.open("w", encoding="utf-8") as f:
            for r in ordered_rows:
                cid = str(r["candidate_id"])
                sp = str(r["split"])
                if sp == "cal":
                    bks = [f"{tid}::single::all"]
                else:
                    fmap = feat_by_cid[cid]
                    bks = [
                        f"{tid}::{sch.name}::{sch.bucket_of(fmap.get(sch.feature) if sch.feature else None)}"
                        for sch in test_schemes
                    ]
                item: dict[str, Any] = {
                    "id": cid,
                    "split": sp,
                    "inputs": r["inputs"],
                    "buckets": bks,
                }
                if op == "join":
                    item["shared_id"] = str(r["shared_id"])
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        bindings = {alias: {"fields": list(b["fields"])} for alias, b in d_reg["bindings"].items()}
        tspec: dict[str, Any] = {
            "task_id": tid,
            "dataset": str(d_reg["dataset"]),
            "path": str(inp_path),
            "sha256": file_hash(inp_path),
            "op": op,
            "predicate": predicate,
            "bindings": bindings,
            "witness_version": "scoped",
        }
        if op == "join":
            tspec["shared_alias"] = str(d_reg["shared_alias"])
        acq_task_specs.append(tspec)

        cal_r = [r for r in rows if r["split"] == "cal"]
        te_r = [r for r in rows if r["split"] == "test"]
        tasks_meta[tid] = {
            "id": tid,
            "source": source_name,
            "cohort": str(matrix_rows[tid]["cohort"]),
            "op": op,
            "split_unit": unit_key,
            "predicate_version": pred_ver,
            "witness_version": "scoped",
            "free_schemes": [s.name for s in free_schemes],
            "paid_schemes": [s.name for s in paid_schemes],
        }
        task_stats[tid] = {
            "source": source_name,
            "cohort": str(matrix_rows[tid]["cohort"]),
            "op": op,
            "predicate_version": pred_ver,
            "n_cal": len(cal_r),
            "n_test": len(te_r),
            "cal_positives": sum(int(r["label"]) for r in cal_r),
            "test_positives": sum(int(r["label"]) for r in te_r),
            "test_positive_pct": round(
                100.0 * sum(int(r["label"]) for r in te_r) / max(1, len(te_r)), 3
            ),
            "free_schemes": [s.name for s in free_schemes],
            "paid_schemes": [s.name for s in paid_schemes],
            "inputs_sha256": tspec["sha256"],
        }

    (out_dir / "bucket_definitions.json").write_text(
        json.dumps(bucket_defs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "tasks_meta.json").write_text(
        json.dumps(tasks_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "paid_feature_fees.json").write_text(
        json.dumps(paid_fees, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"      Features, buckets & JSONL inputs written ({time.perf_counter() - t_f0:.1f}s).",
        flush=True,
    )

    acq_cfg = {
        "dataset": {
            "name": "custom",
            "witness_version": "scoped",
            "tasks": acq_task_specs,
        },
        "models": TIERS,
        "structures": {"S0": True, "S1": [4, 8], "S2": [4, 8]},
        "store": str(out_dir / "store/observations.sqlite"),
        "snapshot": str(out_dir / "snapshot"),
    }
    acq_yaml_path = out_dir / "acquisition.yaml"
    acq_yaml_path.write_text(
        yaml.safe_dump(acq_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    context_report = None
    if validate_context:
        t_v0 = time.perf_counter()
        print(
            "[3/5] Validating 100% of rendered S0/S1/S2 requests (< 32,768 tokens across 4 tiers) ...",
            flush=True,
        )
        context_report = validate_workload_context(acq_cfg)
        print(
            f"      Context clean in {time.perf_counter() - t_v0:.1f}s! "
            f"checked={context_report['checked']:,d} encoded tier-requests, "
            f"max_prompt_tokens={context_report['max_prompt_tokens']:,d} (< 32,768)",
            flush=True,
        )
    else:
        print("[3/5] Skipping full prompt context encoding (--no-validate-context).", flush=True)

    plan_report = None
    if plan_requests:
        t_p0 = time.perf_counter()
        print(
            "[4/5] Running system.acquisition plan & hardware cost-surface accounting ...",
            flush=True,
        )
        plan_report = acquisition_run(acq_cfg, "plan")
        if DEFAULT_SURFACE.exists() and context_report and "by_task" in context_report:
            surf = HardwareCostSurface.load(DEFAULT_SURFACE)
            plan_report["surface_estimate"] = _estimate_surface_hours_from_hist(
                acq_cfg, surf, context_report["by_task"]
            )
        print(f"      Plan completed in {time.perf_counter() - t_p0:.1f}s.", flush=True)
    else:
        print("[4/5] Skipping acquisition plan (--no-plan).", flush=True)

    # Strip verbose token_hist from persisted manifest while keeping per-task checked & max_prompt_tokens
    if context_report and "by_task" in context_report:
        context_report = {
            **context_report,
            "by_task": {
                k: {"checked": v["checked"], "max_prompt_tokens": v["max_prompt_tokens"]}
                for k, v in context_report["by_task"].items()
            },
        }

    elapsed = round(time.perf_counter() - t0, 2)
    manifest = {
        "schema": "main4-workload-a-v1",
        "seed": SEED,
        "protocol": lock_spec["protocol"],
        "witness_version": "scoped",
        "context_admission_rule": DEFAULT_CONTEXT_ADMISSION.__dict__,
        "n_tasks": len(ordered_task_ids),
        "total_cal_candidates": sum(v["n_cal"] for v in task_stats.values()),
        "total_test_candidates": sum(v["n_test"] for v in task_stats.values()),
        "unique_cached_strings_tokenized": len(tok_cache),
        "build_wall_sec": elapsed,
        "sources_lock_sha256": file_hash(SOURCES_LOCK),
        "instructions_yaml_sha256": file_hash(INSTRUCTIONS_YAML),
        "deepmatcher_entity_overlap": dm_overlap,
        "pubmedqa_biodex_pmid_overlap": 0,
        "context_admission_by_task": all_adm,
        "tasks": task_stats,
        "context_validation": context_report,
        "acquisition_plan": plan_report,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[5/5] Main4 Workload A ready in {out_dir} ({elapsed:.1f}s) | "
        f"test={manifest['total_test_candidates']:,d} cal={manifest['total_cal_candidates']:,d}",
        flush=True,
    )
    return manifest


def _estimate_surface_hours_from_hist(
    acq_cfg: dict[str, Any],
    surf: HardwareCostSurface,
    by_task_ctx: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Exact A800 card-hour estimate from validated exact prompt token histograms (w=64)."""
    sec_by_tier: Counter[str] = Counter()
    tok_by_tier: Counter[str] = Counter()
    sec_by_task: dict[str, float] = {}
    reqs_by_task: dict[str, dict[str, int]] = {}

    for tid, info in by_task_ctx.items():
        t_sec = 0.0
        t_counts: Counter[str] = Counter()
        t_tok = 0
        for kind, n_tok, cnt in info.get("token_hist", ()):
            t_counts[kind] += cnt
            t_tok += n_tok * cnt
            for tier in acq_cfg["models"]:
                c = surf.call_cost(tier, kind, n_tok, wave_size=64) * cnt
                sec_by_tier[tier] += c
                tok_by_tier[tier] += n_tok * cnt
                t_sec += c
        sec_by_task[tid] = round(t_sec, 2)
        reqs_by_task[tid] = dict(t_counts) | {"prompt_tokens_per_tier": t_tok}

    tot_sec = sum(sec_by_tier.values())
    return {
        "wave_size_assumed": 64,
        "total_card_hours": round(tot_sec / 3600.0, 2),
        "by_tier_card_hours": {t: round(sec_by_tier[t] / 3600.0, 2) for t in acq_cfg["models"]},
        "by_tier_mtok": {t: round(tok_by_tier[t] / 1e6, 2) for t in acq_cfg["models"]},
        "by_task_card_minutes": {t: round(s / 60.0, 2) for t, s in sec_by_task.items()},
        "per_tier_requests_by_task": reqs_by_task,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Output directory under runs/")
    ap.add_argument(
        "--max-threads", type=int, default=2, help="Max threads per numerical/tokenizer pool"
    )
    ap.add_argument(
        "--no-validate-context", action="store_true", help="Skip full 4-tier prompt encoding audit"
    )
    ap.add_argument("--no-plan", action="store_true", help="Skip system.acquisition plan summary")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow rebuilding into an existing output directory",
    )
    args = ap.parse_args()
    _configure_polite_cpu(args.max_threads)
    pa.set_cpu_count(max(1, min(args.max_threads, os.cpu_count() or 2)))
    build_workload_a(
        args.out,
        validate_context=not args.no_validate_context,
        plan_requests=not args.no_plan,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
