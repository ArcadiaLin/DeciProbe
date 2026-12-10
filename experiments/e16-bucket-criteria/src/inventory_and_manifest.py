"""Step 1 for E16: Read-only server inventory, expanded sample_manifest construction, and cache-reuse accounting.

Strictly read-only with respect to E10/E11/E12/E14/E02 and raw datasets.
Never reads or opens `sealed_fresh_holdout_manifest.json` or `old_V`.
Zero model calls are made in this module.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .prompts import (
    build_tdecision_item,
    clean_plain,
    predicate_hash,
    protocol_hash,
    rendered_input_hash,
    semceb_d_item_to_task_and_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "references" / "datasets"

_BLOCK_BREAK_RE = re.compile(r"(?i)</?(?:br|p|div|li|tr|h[1-6])\b[^>]*>")
_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _strip_html_light(val: Any) -> str:
    """Exact copy of E14 text_utils.strip_html_light for byte-identical ESCI reuse."""
    if val is None or (isinstance(val, float) and val != val):
        return "(empty)"
    text = str(val)
    if not text.strip():
        return "(empty)"
    text = _BLOCK_BREAK_RE.sub("\n", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(ln for ln in lines if ln)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text).strip()
    return text if text else "(empty)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_group_hash(seed: int, family: str, canonical_group_key: str) -> str:
    """E16 README rule: SHA-256 of UTF-8 compact JSON array [seed, family, canonical_group_key]."""
    payload = json.dumps([int(seed), str(family), str(canonical_group_key)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _assert_zero_split_overlap(df: pd.DataFrame, task_id: str) -> None:
    cal = df[df["split"] == "cal"]
    tst = df[df["split"] == "test"]
    assert len(cal) > 0 and len(tst) > 0, f"{task_id}: empty split (cal={len(cal)}, test={len(tst)})"
    ov_grp = set(cal["group_id"]) & set(tst["group_id"])
    assert not ov_grp, f"{task_id}: group_id overlap between cal and test ({len(ov_grp)})"
    ov_key = set(cal["source_candidate_key"]) & set(tst["source_candidate_key"])
    assert not ov_key, f"{task_id}: source_candidate_key overlap ({len(ov_key)})"
    assert df["source_candidate_key"].is_unique, f"{task_id}: duplicate source_candidate_key"
    assert df["candidate_id"].is_unique, f"{task_id}: duplicate candidate_id"


def _char_len_from_inputs_json(inputs_json: str) -> int:
    obj = json.loads(inputs_json)
    total = 0
    for rec in obj.values():
        if isinstance(rec, dict):
            for v in rec.values():
                total += len(str(v))
    return total


# ---------------------------------------------------------------------------
# Task builders (read-only over E14, E11, raw sources, E10/E02)
# ---------------------------------------------------------------------------

def _load_e14_tasks(e14_dir: Path) -> dict[str, dict[str, Any]]:
    tasks = json.loads((e14_dir / "tasks.json").read_text(encoding="utf-8"))
    return {t["id"]: t for t in tasks}


def _build_from_e14_exact(
    e14_dir: Path,
    e14_tasks: dict[str, dict[str, Any]],
    task_id: str,
    family: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    tmeta = e14_tasks[task_id]
    df = pd.read_parquet(e14_dir / "items" / f"{task_id}.parquet").copy()

    if tmeta["op"] == "filter":
        skeys = df["left_doc_id"].astype(str)
    else:
        skeys = df["left_doc_id"].astype(str) + "::" + df["right_doc_id"].astype(str)

    out = pd.DataFrame({
        "candidate_id": df["candidate_id"].astype(str),
        "source_candidate_key": skeys,
        "group_id": df["group_id"].astype(str),
        "split": df["split"].astype(str),
        "left_doc_id": df["left_doc_id"].astype(str),
        "right_doc_id": df["right_doc_id"].astype(str),
        "label": df["label"].astype("Int8"),
        "label_status": df["label_status"].astype(str),
        "source_label_raw": df["source_label_raw"].astype(str),
        "inputs_json": df["inputs_json"].astype(str),
        "char_len": [_char_len_from_inputs_json(s) for s in df["inputs_json"]],
        "nested_slice": "full",
        "e14_reuse_candidate_id": df["candidate_id"].astype(str),
        "e12_reuse_index": -1,
    })
    out["e12_reuse_index"] = out["e12_reuse_index"].astype("Int32")
    _assert_zero_split_overlap(out, task_id)

    meta = {
        "id": task_id,
        "family": family,
        "dataset": tmeta["dataset"],
        "role": "primary_external",
        "parent_query_id": tmeta.get("e13_reuse_query_id") or task_id,
        "op": tmeta["op"],
        "predicate": tmeta["predicate"],
        "predicate_hash": predicate_hash(tmeta["op"], tmeta["predicate"], tmeta["bindings"]),
        "bindings": tmeta["bindings"],
        "label_source": "source_gold",
        "target_selection": int((out["split"] == "cal").sum()),
        "target_evaluation": int((out["split"] == "test").sum()),
        "split_rule": tmeta["split_rule"],
    }
    return meta, out


def _build_esci_expanded(
    cfg: dict[str, Any],
    e14_dir: Path,
    e14_tasks: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], pd.DataFrame]:
    seed = int(cfg["seed"])
    esci_cfg = cfg["sources"]["e14"]["tasks"]["esci_exact"]
    target_cal = int(esci_cfg["selection_target_pairs"])
    target_test = int(esci_cfg["evaluation_target_pairs"])
    tmeta = e14_tasks["esci_exact"]

    # Load existing E14 ESCI rows so we preserve their exact groups, split, and candidate_id reuse
    e14_df = pd.read_parquet(e14_dir / "items/esci_exact.parquet")
    e14_map: dict[tuple[str, str], str] = {}
    existing_qids_by_split: dict[str, list[int]] = {"cal": [], "test": []}
    seen_q: set[int] = set()
    for r in e14_df.itertuples(index=False):
        qid_int = int(str(r.left_doc_id).replace("esci_q_", ""))
        pid = str(r.right_doc_id).replace("esci_p_", "")
        e14_map[(f"esci_q_{qid_int}", f"esci_p_{pid}")] = str(r.candidate_id)
        if qid_int not in seen_q:
            seen_q.add(qid_int)
            existing_qids_by_split[str(r.split)].append(qid_int)

    ex_path = DATA_ROOT / "esci/shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
    pr_path = DATA_ROOT / "esci/shopping_queries_dataset/shopping_queries_dataset_products.parquet"
    ex = pd.read_parquet(
        ex_path,
        columns=["example_id", "query", "query_id", "product_id", "product_locale", "esci_label", "small_version", "split"],
    )
    us = ex[(ex["product_locale"] == "us") & (ex["small_version"] == 1)].copy()

    selected_parts = []
    for src_split, out_split, target_n in [("train", "cal", target_cal), ("test", "test", target_test)]:
        sub = us[us["split"] == src_split].copy()
        counts = sub.groupby("query_id").size().to_dict()
        existing_qids = existing_qids_by_split[out_split]
        existing_set = set(existing_qids)
        assert existing_set <= set(counts.keys()), f"ESCI {out_split}: E14 query_ids missing from source"

        # New groups ordered by sha256([seed, "esci", str(query_id)]) ascending, tie-break by str(query_id)
        new_qids = [int(q) for q in counts.keys() if int(q) not in existing_set]
        new_qids.sort(key=lambda q: (stable_group_hash(seed, "esci", f"esci_q_{q}"), f"esci_q_{q}"))

        chosen_qids: list[int] = list(existing_qids)
        acc = sum(int(counts[q]) for q in chosen_qids)
        for q in new_qids:
            if acc >= target_n:
                break
            chosen_qids.append(q)
            acc += int(counts[q])

        q_rank = {qid: i for i, qid in enumerate(chosen_qids)}
        part = sub[sub["query_id"].isin(q_rank)].copy()
        part["q_rank"] = part["query_id"].map(q_rank)
        part = part.sort_values(["q_rank", "product_id"]).reset_index(drop=True)
        part["out_split"] = out_split
        selected_parts.append(part)

    sel = pd.concat(selected_parts, ignore_index=True)
    needed_pids = set(sel["product_id"].unique().tolist())

    pr = pd.read_parquet(
        pr_path,
        columns=[
            "product_id",
            "product_locale",
            "product_title",
            "product_brand",
            "product_color",
            "product_bullet_point",
            "product_description",
        ],
    )
    pr = pr[(pr["product_locale"] == "us") & (pr["product_id"].isin(needed_pids))].drop_duplicates("product_id")
    pr_map = pr.set_index("product_id")

    cleaned_prod: dict[str, dict[str, str]] = {}
    for pid, prow in pr_map.iterrows():
        cleaned_prod[str(pid)] = {
            "product_title": clean_plain(prow["product_title"]),
            "product_brand": clean_plain(prow["product_brand"]),
            "product_color": clean_plain(prow["product_color"]),
            "product_bullet_point": _strip_html_light(prow["product_bullet_point"]),
            "product_description": _strip_html_light(prow["product_description"]),
        }

    rows = []
    for idx, r in enumerate(sel.itertuples(index=False)):
        qid_str = f"esci_q_{r.query_id}"
        pid_str = f"esci_p_{r.product_id}"
        reuse_cid = e14_map.get((qid_str, pid_str), "")
        inputs_obj = {"a": {"query": clean_plain(r.query)}, "b": cleaned_prod[str(r.product_id)]}
        inputs_json = json.dumps(inputs_obj, ensure_ascii=False)
        rows.append({
            "candidate_id": f"esci_exact:{idx:06d}",
            "source_candidate_key": f"{qid_str}::{pid_str}",
            "group_id": qid_str,
            "split": str(r.out_split),
            "left_doc_id": qid_str,
            "right_doc_id": pid_str,
            "label": 1 if r.esci_label == "E" else 0,
            "label_status": "gold",
            "source_label_raw": str(r.esci_label),
            "inputs_json": inputs_json,
            "char_len": len(inputs_obj["a"]["query"]) + sum(len(v) for v in inputs_obj["b"].values()),
            "nested_slice": "full",
            "e14_reuse_candidate_id": reuse_cid,
            "e12_reuse_index": -1,
        })

    out = pd.DataFrame(rows)
    out["label"] = out["label"].astype("Int8")
    out["e12_reuse_index"] = out["e12_reuse_index"].astype("Int32")
    _assert_zero_split_overlap(out, "esci_exact")

    meta = {
        "id": "esci_exact",
        "family": "esci",
        "dataset": "esci",
        "role": "primary_external",
        "parent_query_id": "esci_exact",
        "op": "join",
        "predicate": tmeta["predicate"],
        "predicate_hash": predicate_hash("join", tmeta["predicate"], tmeta["bindings"]),
        "bindings": tmeta["bindings"],
        "label_source": "source_gold",
        "target_selection": target_cal,
        "target_evaluation": target_test,
        "split_rule": "Preserve E14 ESCI query_ids, append whole query_id groups from official us small_version=1 train/test by sha256([42,'esci',group_id]) ascending; keep_last_group_whole=true",
    }
    return meta, out


def _build_biodex_expanded(cfg: dict[str, Any], e11_root: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    seed = int(cfg["seed"])
    bcfg = cfg["sources"]["biodex"]
    target_cal_art = int(bcfg["selection_target_articles"])
    target_test_art = int(bcfg["evaluation_target_articles"])

    vocab = pd.read_parquet(e11_root / "tables/biodex_train_vocabulary100.parquet")
    assert len(vocab) == int(bcfg["reactions_per_article"])
    old_articles = pd.read_parquet(e11_root / "tables/biodex_articles_sf100.parquet")
    old_pmids = set(old_articles["pmid"].astype(str).tolist())
    assert len(old_pmids) == 100

    test_paths = sorted((DATA_ROOT / "biodex-reactions/data").glob("test-*.parquet"))
    source = pd.concat(
        [pd.read_parquet(p, columns=["pmid", "reactions", "title", "fulltext_processed"]) for p in test_paths],
        ignore_index=True,
    )
    source = source[source["pmid"].notna() & source["fulltext_processed"].notna()].copy()
    source["pmid"] = source["pmid"].astype(str)
    assert source["pmid"].is_unique, "BioDEX test pmids must be unique"

    # Sort old 100 articles by stable hash and split equally 50/50
    old_sorted = sorted(old_pmids, key=lambda p: (stable_group_hash(seed, "biodex", f"biodex_pmid_{p}"), f"biodex_pmid_{p}"))
    old_cal = [p for i, p in enumerate(old_sorted) if i % 2 == 0]
    old_test = [p for i, p in enumerate(old_sorted) if i % 2 == 1]

    # Sort new eligible articles by stable hash and split equally
    new_pmids = [p for p in source["pmid"].tolist() if p not in old_pmids]
    new_sorted = sorted(new_pmids, key=lambda p: (stable_group_hash(seed, "biodex", f"biodex_pmid_{p}"), f"biodex_pmid_{p}"))
    new_cal = [p for i, p in enumerate(new_sorted) if i % 2 == 0]
    new_test = [p for i, p in enumerate(new_sorted) if i % 2 == 1]

    cal_pmids = (old_cal + new_cal)[:target_cal_art]
    test_pmids = (old_test + new_test)[:target_test_art]
    assert not (set(cal_pmids) & set(test_pmids))

    # Nested slice assignment per side: 100 total (50/side = old 100), 250 total (125/side), 1000 total (500/side)
    nested_map: dict[str, str] = {}
    for side_list in (cal_pmids, test_pmids):
        for idx, p in enumerate(side_list):
            if idx < 50:
                nested_map[p] = "100"
            elif idx < 125:
                nested_map[p] = "250"
            else:
                nested_map[p] = "1000"

    selected_pmids = [(p, "cal") for p in cal_pmids] + [(p, "test") for p in test_pmids]
    src_map = source.set_index("pmid")
    vocab_list = [(str(r.doc_id), str(r.name)) for r in vocab.itertuples(index=False)]

    rows = []
    cand_idx = 0
    for pmid, split in selected_pmids:
        srow = src_map.loc[pmid]
        art_doc_id = f"biodex_pmid_{pmid}"
        title_clean = clean_plain(srow["title"])
        text_clean = clean_plain(srow["fulltext_processed"])
        rx_set = set(str(srow["reactions"]).split(", "))
        nslice = nested_map[pmid]
        art_len = len(title_clean) + len(text_clean)
        for r_doc_id, r_name in vocab_list:
            lbl = 1 if r_name in rx_set else 0
            inputs_json = json.dumps(
                {"a": {"title": title_clean, "fulltext_processed": text_clean}, "b": {"name": r_name}},
                ensure_ascii=False,
            )
            rows.append({
                "candidate_id": f"biodex_reaction:{cand_idx:06d}",
                "source_candidate_key": f"{art_doc_id}::{r_doc_id}",
                "group_id": art_doc_id,
                "split": split,
                "left_doc_id": art_doc_id,
                "right_doc_id": r_doc_id,
                "label": lbl,
                "label_status": "source_reference",
                "source_label_raw": "in_reactions" if lbl == 1 else "absent_from_reactions",
                "inputs_json": inputs_json,
                "char_len": art_len + len(r_name),
                "nested_slice": nslice,
                "e14_reuse_candidate_id": "",
                "e12_reuse_index": -1,
            })
            cand_idx += 1

    out = pd.DataFrame(rows)
    out["label"] = out["label"].astype("Int8")
    out["e12_reuse_index"] = out["e12_reuse_index"].astype("Int32")
    _assert_zero_split_overlap(out, "biodex_reaction")

    bindings = {
        "a": {"table": "biodex_articles_official_test", "fields": ["title", "fulltext_processed"]},
        "b": {"table": "biodex_train_vocabulary100", "fields": ["name"]},
    }
    pred = "The article {a.title} and {a.fulltext_processed} reports an adverse reaction corresponding to {b.name}."
    meta = {
        "id": "biodex_reaction",
        "family": "biodex",
        "dataset": "biodex",
        "role": "primary_external",
        "parent_query_id": "biodex_reaction_sf100",
        "op": "join",
        "predicate": pred,
        "predicate_hash": predicate_hash("join", pred, bindings),
        "bindings": bindings,
        "label_source": "source_annotation_membership",
        "target_selection": target_cal_art * len(vocab_list),
        "target_evaluation": target_test_art * len(vocab_list),
        "nested_article_targets": list(bcfg["nested_total_article_targets"]),
        "split_rule": "Old E11 100 articles hash-sorted and split 50/50 (nested_slice=100); new official test articles hash-sorted and balanced to 500/500 (nested_slice=250, 1000); full Cartesian with frozen E11 train top-100 vocabulary",
    }
    return meta, out


def _build_e11_complements(
    e14_dfs: dict[str, pd.DataFrame],
    e14_tasks: dict[str, dict[str, Any]],
) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    results: list[tuple[dict[str, Any], pd.DataFrame]] = []

    # 1. movie_negative: shares movie_positive groups & split
    mp = e14_dfs["movie_positive"]
    mn = mp.copy()
    mn["candidate_id"] = [f"movie_negative:{i:06d}" for i in range(len(mn))]
    mn["label"] = (1 - mn["label"].astype(int)).astype("Int8")
    mn["e14_reuse_candidate_id"] = ""
    _assert_zero_split_overlap(mn, "movie_negative")
    pred_mn = "The review {a.review_text} expresses an overall negative opinion of the movie."
    b_mn = e14_tasks["movie_positive"]["bindings"]
    results.append((
        {
            "id": "movie_negative",
            "family": "movie",
            "dataset": "movie",
            "role": "primary_external",
            "parent_query_id": "movie_negative_sf1000",
            "op": "filter",
            "predicate": pred_mn,
            "predicate_hash": predicate_hash("filter", pred_mn, b_mn),
            "bindings": b_mn,
            "label_source": "source_gold",
            "target_selection": int((mn["split"] == "cal").sum()),
            "target_evaluation": int((mn["split"] == "test").sum()),
            "split_rule": "Shared groups and cal/test split with movie_positive; label = is_negative (1 - is_positive)",
        },
        mn,
    ))

    # 2. fever_refutes: shares fever_supports groups & split
    fs = e14_dfs["fever_supports"]
    fr = fs.copy()
    fr["candidate_id"] = [f"fever_refutes:{i:06d}" for i in range(len(fr))]
    fr["label"] = (fr["source_label_raw"] == "REFUTES").astype("Int8")
    fr["e14_reuse_candidate_id"] = ""
    _assert_zero_split_overlap(fr, "fever_refutes")
    pred_fr = "The evidence {a.evidence_text} refutes the claim {a.claim_text}."
    b_fr = e14_tasks["fever_supports"]["bindings"]
    results.append((
        {
            "id": "fever_refutes",
            "family": "fever",
            "dataset": "fever",
            "role": "primary_external",
            "parent_query_id": "fever_refutes_sf1000",
            "op": "filter",
            "predicate": pred_fr,
            "predicate_hash": predicate_hash("filter", pred_fr, b_fr),
            "bindings": b_fr,
            "label_source": "source_gold",
            "target_selection": int((fr["split"] == "cal").sum()),
            "target_evaluation": int((fr["split"] == "test").sum()),
            "split_rule": "Shared groups and cal/test split with fever_supports (official paper_dev/paper_test); label = (source_label == REFUTES)",
        },
        fr,
    ))

    # 3. enron_nonnews: shares enron_entity groups & split; label valid only when mentions_entity == 1
    ee = e14_dfs["enron_entity"]
    ep = e14_dfs["enron_pipeline"].set_index("source_candidate_key")
    en = ee.copy()
    en["candidate_id"] = [f"enron_nonnews:{i:06d}" for i in range(len(en))]
    new_labels: list[int | None] = []
    new_status: list[str] = []
    new_raw: list[str] = []
    for r in ee.itertuples(index=False):
        if int(r.label) == 1:
            fraud = int(ep.loc[r.source_candidate_key, "label"])
            new_labels.append(fraud)
            new_status.append("gold")
            new_raw.append(str(fraud))
        else:
            new_labels.append(None)
            new_status.append("unknown")
            new_raw.append("unknown_outside_mentions_entity")
    en["label"] = pd.array(new_labels, dtype="Int8")
    en["label_status"] = new_status
    en["source_label_raw"] = new_raw
    en["e14_reuse_candidate_id"] = ""
    _assert_zero_split_overlap(en, "enron_nonnews")
    pred_en = "The email {a.email_text} does not quote a news article or outside source."
    b_en = e14_tasks["enron_entity"]["bindings"]
    results.append((
        {
            "id": "enron_nonnews",
            "family": "enron",
            "dataset": "enron",
            "role": "primary_external",
            "parent_query_id": "enron_nonnews_sf1000",
            "op": "filter",
            "predicate": pred_en,
            "predicate_hash": predicate_hash("filter", pred_en, b_en),
            "bindings": b_en,
            "label_source": "conditional_source_gold",
            "target_selection": int((en["split"] == "cal").sum()),
            "target_evaluation": int((en["split"] == "test").sum()),
            "split_rule": "Shared groups and cal/test split with enron_entity; label valid when mentions_entity == 1, else unknown",
        },
        en,
    ))

    return results


def _parse_semceb_aliases(datasets: list[str] | tuple[str, ...] | str) -> list[tuple[str, str]]:
    """Parse SemCEB query `datasets` (either `['table AS p1', 'table AS p2']` or `'p1:table, p2:table'`)."""
    items = [p.strip() for p in datasets.split(",") if p.strip()] if isinstance(datasets, str) else [str(x).strip() for x in datasets if str(x).strip()]
    out: list[tuple[str, str]] = []
    for i, ds in enumerate(items):
        if ":" in ds and not re.search(r"\s+as\s+", ds, flags=re.IGNORECASE):
            alias, tbl = ds.split(":", 1)
            out.append((alias.strip(), tbl.strip()))
        else:
            parts = re.split(r"\s+as\s+", ds, flags=re.IGNORECASE)
            tbl = parts[0].strip()
            alias = parts[1].strip() if len(parts) > 1 else f"t{i}"
            out.append((alias, tbl))
    return out


def _build_semceb_regression(cfg: dict[str, Any]) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """Load the 12 SemCEB D queries strictly from D-only frozen_splits without touching sealed_fresh_holdout."""
    from .prompts import PLACEHOLDER_RE, render_semceb_field_value

    e10_cfg = json.loads((REPO_ROOT / "experiments/e10-prototype-v2/config.json").read_text(encoding="utf-8"))
    d_explore = list(e10_cfg["phase2_scaled_queries"]["d_explore_queries"])
    d_confirm = list(e10_cfg["phase2_scaled_queries"]["d_confirm_queries"])
    all_qids = [(q, "cal") for q in d_explore] + [(q, "test") for q in d_confirm]

    splits = json.loads((REPO_ROOT / "runs/operator-zoo/frozen_splits.json").read_text(encoding="utf-8"))
    dev_q_set = set(splits["dev_queries"])
    val_q_set = set(splits["val_queries"])

    e02_data = REPO_ROOT / "experiments/e02-semceb-oracle/data"
    q_map: dict[str, dict[str, Any]] = {}
    with (e02_data / "queries_89.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            q = json.loads(s)
            q_map[f"Q{int(q['id']):03d}"] = q

    slice_cache: dict[str, pd.DataFrame] = {}

    def _get_slice(tbl_name: str) -> pd.DataFrame:
        pq_name = "reviews_sf1000" if tbl_name in ("reviews_sf1000_cap2000", "reviews_sf1000_full") else tbl_name
        if pq_name not in slice_cache:
            slice_cache[pq_name] = pd.read_parquet(e02_data / "slices" / f"{pq_name}.parquet")
        return slice_cache[pq_name]

    def _split_key(tbl_name: str, use_full_reviews: bool = False) -> str:
        if tbl_name == "reviews_sf1000":
            return "reviews_sf1000_full" if use_full_reviews else "reviews_sf1000_cap2000"
        return tbl_name

    paths = cfg["paths"]
    f_lbl_df = pd.read_parquet(REPO_ROOT / paths["semceb_labels_filter_parquet"])
    j_lbl_df = pd.read_parquet(REPO_ROOT / paths["semceb_labels_join_parquet"])
    f_doc_col = "left_doc_id" if "left_doc_id" in f_lbl_df.columns else "doc_id"
    f_lbl_map = {
        (int(q), str(d)): int(v)
        for q, d, v in zip(f_lbl_df["query_id"], f_lbl_df[f_doc_col], f_lbl_df["verdict"])
    }
    j_lbl_map = {
        (int(q), str(l), str(r)): int(v)
        for q, l, r, v in zip(j_lbl_df["query_id"], j_lbl_df["left_doc_id"], j_lbl_df["right_doc_id"], j_lbl_df["verdict"])
    }

    e12_dir = REPO_ROOT / paths["e12_scaled_tdecision_dir"]
    s12_sample = json.loads((e12_dir / "t_decision_1_2b_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
    e12_lens = {qid: len(arr) for qid, arr in s12_sample.items()}

    semceb_label_source = str(cfg["sources"]["semceb"]["reference_label"])
    results: list[tuple[dict[str, Any], pd.DataFrame]] = []

    for qid, split_name in all_qids:
        assert qid in dev_q_set and qid not in val_q_set, f"SemCEB D-only violation: {qid}"
        q = q_map[qid]
        qid_int = int(qid.lstrip("Q"))
        is_join = (q.get("op") == "join") or (q.get("right_table") is not None)
        raw_filter = str(q["filter"])
        refs = PLACEHOLDER_RE.findall(raw_filter)

        rows = []
        if not is_join:
            ltbl = str(q["left_table"])
            use_full_rev = qid in ("Q047", "Q023", "Q022")
            sp_key = _split_key(ltbl, use_full_reviews=use_full_rev)
            d_ids = list(splits["doc_ids"][sp_key]["D"])
            if use_full_rev:
                d_ids = d_ids[:3000]
            v_ids = set(splits["doc_ids"][sp_key].get("V", []))
            assert not (set(d_ids) & v_ids), f"Corrupt splits in {sp_key}"

            cols = list(dict.fromkeys(r.split(".")[-1] for r in refs))
            assert cols, f"SemCEB {qid}: failed to extract filter columns from {raw_filter!r}"
            df_tbl = _get_slice(ltbl)
            df_tbl = df_tbl[df_tbl["doc_id"].isin(set(d_ids))]
            row_map = {str(r["doc_id"]): r for _, r in df_tbl.iterrows()}

            bindings = {"a": {"fields": cols}}
            left_alias = right_alias = None
            idx = 0
            for did in d_ids:
                if did not in row_map or (qid_int, did) not in f_lbl_map:
                    continue
                row = row_map[did]
                raw_a = {c: (None if pd.isna(row[c]) else row[c]) for c in cols}
                clen = sum(len(render_semceb_field_value(c, raw_a[c])) for c in cols)
                lbl = f_lbl_map[(qid_int, did)]
                rows.append({
                    "candidate_id": f"semceb_{qid}:{idx:06d}",
                    "source_candidate_key": f"{qid}:{did}",
                    "group_id": str(row.get("parent_asin") or did),
                    "split": split_name,
                    "left_doc_id": did,
                    "right_doc_id": "",
                    "label": int(lbl),
                    "label_status": semceb_label_source,
                    "source_label_raw": str(int(lbl)),
                    "inputs_json": json.dumps({"a": raw_a}, ensure_ascii=False),
                    "char_len": int(clen),
                    "nested_slice": "full",
                    "e14_reuse_candidate_id": "",
                    "e12_reuse_index": idx,
                })
                idx += 1
        else:
            ltbl, rtbl = str(q["left_table"]), str(q["right_table"])
            lk, rk = _split_key(ltbl), _split_key(rtbl)
            l_dids = list(splits["doc_ids"][lk]["D"])
            r_dids = list(splits["doc_ids"][rk]["D"])
            assert not (set(l_dids) & set(splits["doc_ids"][lk].get("V", [])))
            assert not (set(r_dids) & set(splits["doc_ids"][rk].get("V", [])))

            (left_alias, _), (right_alias, _) = _parse_semceb_aliases(q["datasets"])
            l_cols = list(dict.fromkeys(r.split(".")[1] for r in refs if r.startswith(f"{left_alias}.")))
            r_cols = list(dict.fromkeys(r.split(".")[1] for r in refs if r.startswith(f"{right_alias}.")))
            assert l_cols and r_cols, (
                f"SemCEB {qid}: failed to extract join columns l={l_cols}, r={r_cols} "
                f"for aliases ({left_alias!r}, {right_alias!r}) from {q['datasets']!r}"
            )
            bindings = {left_alias: {"fields": l_cols}, right_alias: {"fields": r_cols}}

            ldf = _get_slice(ltbl)
            ldf = ldf[ldf["doc_id"].isin(set(l_dids))]
            lmap = {str(r["doc_id"]): r for _, r in ldf.iterrows()}
            rdf = _get_slice(rtbl)
            rdf = rdf[rdf["doc_id"].isin(set(r_dids))]
            rmap = {str(r["doc_id"]): r for _, r in rdf.iterrows()}

            self_join = (ltbl == rtbl)
            idx = 0
            for ld in l_dids:
                if ld not in lmap:
                    continue
                lrow = lmap[ld]
                raw_l = {c: (None if pd.isna(lrow[c]) else lrow[c]) for c in l_cols}
                l_len = sum(len(render_semceb_field_value(c, raw_l[c])) for c in l_cols)
                grp = str(lrow.get("parent_asin") or ld)
                for rd in r_dids:
                    if self_join and ld == rd:
                        continue
                    if rd not in rmap or (qid_int, ld, rd) not in j_lbl_map:
                        continue
                    rrow = rmap[rd]
                    raw_r = {c: (None if pd.isna(rrow[c]) else rrow[c]) for c in r_cols}
                    r_len = sum(len(render_semceb_field_value(c, raw_r[c])) for c in r_cols)
                    lbl = j_lbl_map[(qid_int, ld, rd)]
                    rows.append({
                        "candidate_id": f"semceb_{qid}:{idx:06d}",
                        "source_candidate_key": f"{qid}:{ld}::{rd}",
                        "group_id": grp,
                        "split": split_name,
                        "left_doc_id": ld,
                        "right_doc_id": rd,
                        "label": int(lbl),
                        "label_status": semceb_label_source,
                        "source_label_raw": str(int(lbl)),
                        "inputs_json": json.dumps({left_alias: raw_l, right_alias: raw_r}, ensure_ascii=False),
                        "char_len": int(l_len + r_len),
                        "nested_slice": "full",
                        "e14_reuse_candidate_id": "",
                        "e12_reuse_index": idx,
                    })
                    idx += 1

        assert len(rows) == e12_lens.get(qid, -1), (
            f"SemCEB {qid}: D-all item count ({len(rows)}) != E12 scaled12 count ({e12_lens.get(qid)})"
        )
        out = pd.DataFrame(rows)
        out["label"] = out["label"].astype("Int8")
        out["e12_reuse_index"] = out["e12_reuse_index"].astype("Int32")
        assert out["source_candidate_key"].is_unique

        op_str = "join" if is_join else "filter"
        meta = {
            "id": f"semceb_{qid}",
            "semceb_qid": qid,
            "family": "semceb",
            "dataset": "semceb",
            "role": "semceb_regression",
            "parent_query_id": qid,
            "op": op_str,
            "predicate": raw_filter,
            "predicate_hash": predicate_hash(op_str, raw_filter, bindings),
            "bindings": bindings,
            "left_alias": left_alias,
            "right_alias": right_alias,
            "label_source": semceb_label_source,
            "target_selection": len(out) if split_name == "cal" else 0,
            "target_evaluation": len(out) if split_name == "test" else 0,
            "split_rule": f"E10 phase2_scaled_queries ({'d_explore_queries -> cal' if split_name == 'cal' else 'd_confirm_queries -> test'}); D-all strictly from frozen_splits without touching sealed_fresh_holdout or old_V",
        }
        results.append((meta, out))

    return results


# ---------------------------------------------------------------------------
# Cache reuse verification & empirical cost estimation
# ---------------------------------------------------------------------------

def _load_e14_prediction_keys(e14_pred_dir: Path, tier: str, task_id: str, expected_protocol: str | None) -> set[str]:
    if not expected_protocol:
        return set()
    p = e14_pred_dir / tier / f"{task_id}.jsonl"
    if not p.exists():
        return set()
    ok: set[str] = set()
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if obj.get("protocol") == expected_protocol and not obj.get("invalid", False):
                ok.add(str(obj["candidate_id"]))
    return ok


def _calibrate_card_sec_per_1m_tokens(run_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Derive empirical GPU card-sec per 1M input tokens from E14 cost_ledger and E16 Step 2."""
    ledger_path = REPO_ROOT / "runs/e14-gold-loss-ladder/cost_ledger.jsonl"
    rates: dict[str, dict[str, Any]] = {}
    if ledger_path.exists():
        recs = [json.loads(l) for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for tier in ("tdec_2b", "tdec_4b", "tdec_9b"):
            segs = [r for r in recs if r.get("event_type") == "task_segment" and r.get("tier") == tier]
            tot_tok = sum(int(r.get("input_tokens", 0)) for r in segs)
            tot_cs = sum(float(r.get("gpu_card_sec", 0.0)) for r in segs)
            if tot_tok > 0:
                rates[tier] = {
                    "card_sec_per_1m_tokens": round(tot_cs / (tot_tok / 1e6), 2),
                    "basis": "e14_measured_cost_ledger",
                }
    # Use Step 2 measured throughput for 0.8B and 27B when available; fallback to conservative estimate
    r2b = float(rates.get("tdec_2b", {}).get("card_sec_per_1m_tokens", 35.0))
    r9b = float(rates.get("tdec_9b", {}).get("card_sec_per_1m_tokens", 125.0))
    for tier, fallback_rate, fallback_basis in [
        ("tdec_0p8b", round(r2b * 0.55, 2), "estimated_0.55x_of_2b_pending_step2_smoke"),
        ("tdec_27b", round(r9b * 2.80, 2), "estimated_2.80x_of_9b_pending_step2_smoke"),
    ]:
        s2_path = (run_dir / "step2_protocol_selection" / f"{tier}_protocol_selection.json") if run_dir else None
        if s2_path and s2_path.exists():
            s2 = json.loads(s2_path.read_text(encoding="utf-8"))
            rates[tier] = {
                "card_sec_per_1m_tokens": round(float(s2["recommended_card_sec_per_1m_tokens"]), 2),
                "basis": "e16_step2_measured_d2",
            }
        else:
            rates[tier] = {"card_sec_per_1m_tokens": fallback_rate, "basis": fallback_basis}
    return rates


def build_inventory_and_manifest(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    paths = cfg["paths"]
    run_dir = REPO_ROOT / paths["run_dir"]
    manifest_dir = run_dir / "sample_manifest"
    items_dir = manifest_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    e14_dir = REPO_ROOT / paths["e14_dataset_dir"]
    e14_pred_dir = REPO_ROOT / paths["e14_predictions_dir"]
    e11_root = REPO_ROOT / paths["e11_validation_root"]
    e12_dir = REPO_ROOT / paths["e12_scaled_tdecision_dir"]

    e14_tasks = _load_e14_tasks(e14_dir)

    all_built: list[tuple[dict[str, Any], pd.DataFrame]] = []
    e14_built_dfs: dict[str, pd.DataFrame] = {}

    # 1) E14 unchanged 5 tasks
    for tid, fam in [
        ("movie_positive", "movie"),
        ("fever_supports", "fever"),
        ("enron_entity", "enron"),
        ("enron_pipeline", "enron"),
        ("rotowire_points20", "rotowire"),
    ]:
        meta, df = _build_from_e14_exact(e14_dir, e14_tasks, tid, fam)
        e14_built_dfs[tid] = df
        all_built.append((meta, df))

    # 2) ESCI expanded
    meta_esci, df_esci = _build_esci_expanded(cfg, e14_dir, e14_tasks)
    all_built.append((meta_esci, df_esci))

    # 3) BioDEX expanded
    meta_bio, df_bio = _build_biodex_expanded(cfg, e11_root)
    all_built.append((meta_bio, df_bio))

    # 4) E11 complements (movie_negative, fever_refutes, enron_nonnews)
    all_built.extend(_build_e11_complements(e14_built_dfs, e14_tasks))

    # 5) SemCEB 12 D queries
    all_built.extend(_build_semceb_regression(cfg))

    # Write parquets & collect manifest records
    tasks_meta_list: list[dict[str, Any]] = []
    manifest_records: list[dict[str, Any]] = []

    # Pre-check E12 scaled12 files availability for 2B/4B/9B
    e12_tier_files = {
        "tdec_2b": e12_dir / "t_decision_1_2b_b0_scaled12.json",
        "tdec_4b": e12_dir / "t_decision_1_4b_b0_scaled12.json",
        "tdec_9b": e12_dir / "t_decision_1_9b_b0_scaled12.json",
    }
    e12_avail: dict[str, dict[str, int]] = {}
    for tier, fp in e12_tier_files.items():
        if fp.exists():
            qmap = json.loads(fp.read_text(encoding="utf-8"))["queries"]
            e12_avail[tier] = {q: len(arr) for q, arr in qmap.items()}
        else:
            e12_avail[tier] = {}

    rates = _calibrate_card_sec_per_1m_tokens(run_dir)
    tiers = list(cfg["models"].keys())
    backfill_matrix: list[dict[str, Any]] = []

    for meta, df in all_built:
        tid = meta["id"]
        pq_path = items_dir / f"{tid}.parquet"
        df.to_parquet(pq_path, index=False)
        fhash = sha256_file(pq_path)

        # Compute representative sample prompt hashes (first row) for audit
        first_inputs = json.loads(df["inputs_json"].iloc[0])
        sample_hashes = {}
        for tier, mcfg in cfg["models"].items():
            proto = mcfg.get("protocol")
            if proto:
                st, q, opts = build_tdecision_item(proto, meta, first_inputs)
                sample_hashes[tier] = {
                    "protocol": proto,
                    "protocol_hash": protocol_hash(proto)[:16],
                    "sample_rendered_input_hash": rendered_input_hash(proto, st, q, opts)[:16],
                }

        meta["parquet_relpath"] = f"items/{tid}.parquet"
        meta["parquet_sha256"] = fhash
        meta["sample_prompt_hashes"] = sample_hashes
        tasks_meta_list.append(meta)

        for sp in ("cal", "test"):
            sub = df[df["split"] == sp]
            if len(sub) == 0:
                continue
            target_n = meta["target_selection"] if sp == "cal" else meta["target_evaluation"]
            labeled_mask = sub["label"].notna()
            pos_n = int((sub.loc[labeled_mask, "label"] == 1).sum())
            manifest_records.append({
                "task_id": tid,
                "family": meta["family"],
                "role": meta["role"],
                "parent_query_id": meta["parent_query_id"],
                "predicate_hash": meta["predicate_hash"][:16],
                "split": sp,
                "label_source": meta["label_source"],
                "target_count": int(target_n),
                "actual_count": int(len(sub)),
                "shortfall": max(0, int(target_n) - int(len(sub))),
                "group_count": int(sub["group_id"].nunique()),
                "labeled_count": int(labeled_mask.sum()),
                "unknown_count": int((~labeled_mask).sum()),
                "positive_count": pos_n,
                "positive_rate_labeled": round(pos_n / max(1, int(labeled_mask.sum())), 4),
                "mean_char_len": round(float(sub["char_len"].mean()), 1),
            })

        # Estimate input tokens per item (~char_len / 3.8 + 115 prompt overhead)
        est_tok_per_item = float(df["char_len"].mean()) / 3.8 + 115.0
        n_total = len(df)

        for tier in tiers:
            mcfg = cfg["models"][tier]
            proto = mcfg.get("protocol")
            if meta["role"] == "primary_external":
                e14_ok = _load_e14_prediction_keys(e14_pred_dir, tier, tid, proto)
                if e14_ok:
                    reusable = int(df["e14_reuse_candidate_id"].isin(e14_ok).sum())
                else:
                    reusable = 0
            else:
                qid = meta["semceb_qid"]
                e12_expected_proto = {
                    "tdec_2b": "D2_famB_g5",
                    "tdec_4b": "D4_spec_9seg_qpred",
                    "tdec_9b": "D1_famA_9seg",
                }.get(tier)
                reusable = int(n_total) if (proto and proto == e12_expected_proto and e12_avail.get(tier, {}).get(qid, 0) == n_total) else 0

            missing = n_total - reusable
            est_missing_tokens = int(round(missing * est_tok_per_item))
            rate = rates[tier]["card_sec_per_1m_tokens"]
            est_card_sec = round((est_missing_tokens / 1e6) * rate, 2)
            backfill_matrix.append({
                "task_id": tid,
                "family": meta["family"],
                "role": meta["role"],
                "tier": tier,
                "protocol": proto,
                "total_items": n_total,
                "reusable_items": reusable,
                "missing_items": missing,
                "est_tok_per_item": round(est_tok_per_item, 1),
                "est_missing_input_tokens": est_missing_tokens,
                "est_gpu_card_sec": est_card_sec,
            })

    (manifest_dir / "tasks.json").write_text(
        json.dumps(tasks_meta_list, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Summarize totals
    def _agg_role(role_name: str) -> dict[str, Any]:
        recs = [r for r in manifest_records if r["role"] == role_name]
        b_recs = [b for b in backfill_matrix if b["role"] == role_name]
        by_tier = {}
        for tier in tiers:
            tb = [b for b in b_recs if b["tier"] == tier]
            by_tier[tier] = {
                "total_items": sum(x["total_items"] for x in tb),
                "reusable_items": sum(x["reusable_items"] for x in tb),
                "missing_items": sum(x["missing_items"] for x in tb),
                "est_missing_input_tokens": sum(x["est_missing_input_tokens"] for x in tb),
                "est_gpu_card_sec": round(sum(x["est_gpu_card_sec"] for x in tb), 1),
                "est_gpu_card_hr": round(sum(x["est_gpu_card_sec"] for x in tb) / 3600.0, 2),
            }
        return {
            "total_candidates": sum(r["actual_count"] for r in recs),
            "selection_candidates": sum(r["actual_count"] for r in recs if r["split"] == "cal"),
            "evaluation_candidates": sum(r["actual_count"] for r in recs if r["split"] == "test"),
            "labeled_candidates": sum(r["labeled_count"] for r in recs),
            "unknown_candidates": sum(r["unknown_count"] for r in recs),
            "total_shortfall": sum(r["shortfall"] for r in recs),
            "by_tier": by_tier,
        }

    primary_summary = _agg_role("primary_external")
    semceb_summary = _agg_role("semceb_regression")
    grand_card_sec = round(sum(b["est_gpu_card_sec"] for b in backfill_matrix), 1)

    sample_manifest_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": cfg.get("profile", "default"),
        "seed": int(cfg["seed"]),
        "semceb_reference_label": cfg["sources"]["semceb"]["reference_label"],
        "sealed_holdout_untouched": True,
        "excluded_partitions": cfg["paths"]["excluded_partitions"],
        "records": manifest_records,
    }
    (manifest_dir / "manifest.json").write_text(
        json.dumps(sample_manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    inventory_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": cfg.get("profile", "default"),
        "config_path": cfg["_resolved_config_path"],
        "semceb_reference_label": cfg["sources"]["semceb"]["reference_label"],
        "pending_protocol_freeze_tiers": [t for t, m in cfg["models"].items() if m.get("protocol") is None],
        "throughput_model_card_sec_per_1m_tokens": rates,
        "primary_external_summary": primary_summary,
        "semceb_regression_summary": semceb_summary,
        "grand_totals": {
            "total_observation_slots_5tiers": sum(b["total_items"] for b in backfill_matrix),
            "reusable_observation_slots": sum(b["reusable_items"] for b in backfill_matrix),
            "missing_observation_slots": sum(b["missing_items"] for b in backfill_matrix),
            "est_total_missing_input_tokens": sum(b["est_missing_input_tokens"] for b in backfill_matrix),
            "est_total_gpu_card_sec": grand_card_sec,
            "est_total_gpu_card_hr": round(grand_card_sec / 3600.0, 2),
            "est_wall_hr_on_3_a800": round(grand_card_sec / 3600.0 / 3.0, 2),
        },
        "backfill_matrix": backfill_matrix,
    }
    inv_path = run_dir / "inventory.json"
    inv_path.write_text(json.dumps(inventory_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return inventory_payload
