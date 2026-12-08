"""Frozen dataset construction for E14 with strict zero-leakage cal/test splits.

Constructs 6 tasks across 5 natural-gold datasets:
  1. movie_positive     : 10,000 rows (5,000 cal / 5,000 test)
  2. fever_supports     : 13,332 rows (official paper_dev 6,666 cal / paper_test 6,666 test)
  3. enron_entity       : 1,000 rows  (500 cal / 500 test, aligned with E11/E13 IDs)
  4. enron_pipeline     : 1,000 rows  (500 cal / 500 test, same email split as enron_entity)
  5. rotowire_points20  : 4,699 pairs (364 games cal / 364 games test, 4,354 labeled + 345 unknown)
  6. esci_exact         : ~10,000 pairs (us small_version=1, whole query_id groups from train/test)
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .text_utils import clean_movie_review, clean_plain, strip_html_light

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "references" / "datasets"
E11_RUN = REPO_ROOT / "runs" / "e11-dataset-construction" / "validation-seed42-v1"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _shuffled(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    return df.sample(frac=1.0, replace=False, random_state=seed).reset_index(drop=True)


def _assert_zero_overlap(df: pd.DataFrame, task_id: str) -> None:
    cal = df[df["split"] == "cal"]
    tst = df[df["split"] == "test"]
    assert len(cal) > 0 and len(tst) > 0, f"{task_id}: empty split"
    ov_cand = set(cal["candidate_id"]) & set(tst["candidate_id"])
    assert not ov_cand, f"{task_id}: candidate_id overlap={len(ov_cand)}"
    ov_grp = set(cal["group_id"]) & set(tst["group_id"])
    assert not ov_grp, f"{task_id}: group_id overlap={len(ov_grp)}"
    ov_left = set(cal["left_doc_id"]) & set(tst["left_doc_id"])
    assert not ov_left, f"{task_id}: left_doc_id overlap={len(ov_left)}"


def _build_movie(cfg: dict[str, Any], seed: int) -> tuple[dict[str, Any], pd.DataFrame, list[Path]]:
    src_path = DATA_ROOT / "stretto-benchmarks/reasondb/evaluation/benchmarks/files/reviews_10000.csv"
    gt_path = DATA_ROOT / "stretto-benchmarks/reasondb/evaluation/ground_truth/movie/movie_reviews_huge.csv"
    src = pd.read_csv(src_path)
    gt = pd.read_csv(gt_path)
    assert gt["_index_reviews"].is_unique and set(gt["_index_reviews"]) == set(range(len(src)))
    gt = gt.set_index("_index_reviews").loc[range(len(src))]

    frame = pd.DataFrame({
        "source_row": list(range(len(src))),
        "left_doc_id": [f"movie_row_{i:05d}" for i in range(len(src))],
        "review_text_raw": src["reviewtext"].tolist(),
        "label": gt["is_positive"].astype(int).tolist(),
        "source_label_raw": gt["sentiment"].astype(str).tolist(),
    })
    frame = _shuffled(frame, seed)
    n_cal = int(cfg.get("target_cal", 5000))
    n_test = int(cfg.get("target_test", 5000))
    assert n_cal + n_test == len(frame)

    rows = []
    for idx, r in enumerate(frame.itertuples(index=False)):
        split = "cal" if idx < n_cal else "test"
        cleaned = clean_movie_review(r.review_text_raw)
        rows.append({
            "candidate_id": f"movie_positive:{idx:06d}",
            "e11_candidate_id": "",
            "split": split,
            "group_id": r.left_doc_id,
            "left_doc_id": r.left_doc_id,
            "right_doc_id": "",
            "label": int(r.label),
            "label_status": "gold",
            "source_label_raw": r.source_label_raw,
            "inputs_json": json.dumps({"a": {"review_text": cleaned}}, ensure_ascii=False),
        })
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("Int8")
    _assert_zero_overlap(df, "movie_positive")
    meta = {
        "id": "movie_positive",
        "dataset": "movie",
        "op": "filter",
        "predicate": cfg["predicate"],
        "bindings": {"a": {"table": "movie_10k", "fields": ["review_text"]}},
        "e13_reuse_query_id": None,
        "split_rule": "seed=42 shuffle of 10,000 Rotten Tomatoes reviews; first 5,000 cal, last 5,000 test",
    }
    return meta, df, [src_path, gt_path]


def _build_fever(cfg: dict[str, Any], seed: int) -> tuple[dict[str, Any], pd.DataFrame, list[Path]]:
    dev_path = DATA_ROOT / "fever/paper_dev.jsonl"
    test_path = DATA_ROOT / "fever/paper_test.jsonl"
    wiki_zip = DATA_ROOT / "fever/wiki-pages.zip"

    records: list[dict[str, Any]] = []
    groups: dict[str, list[Any]] = {}
    needed: dict[str, set[int]] = {}

    for split_name, path in [("cal", dev_path), ("test", test_path)]:
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                rec = json.loads(line)
                lbl = rec["label"]
                if lbl not in ("SUPPORTS", "REFUTES"):
                    continue
                chosen = next(
                    (
                        grp
                        for grp in rec["evidence"]
                        if grp
                        and all(
                            len(e) == 4
                            and isinstance(e[2], str)
                            and e[2]
                            and isinstance(e[3], int)
                            and e[3] >= 0
                            for e in grp
                        )
                    ),
                    None,
                )
                if chosen is None:
                    raise ValueError(f"FEVER claim {rec['id']} has no complete evidence group")
                doc_id = f"fever_claim_{rec['id']}"
                groups[doc_id] = chosen
                for _, _, page_id, sent_id in chosen:
                    needed.setdefault(unicodedata.normalize("NFC", page_id), set()).add(sent_id)
                records.append({
                    "split": split_name,
                    "doc_id": doc_id,
                    "claim_id": rec["id"],
                    "claim_text": str(rec["claim"]),
                    "label": 1 if lbl == "SUPPORTS" else 0,
                    "source_label_raw": lbl,
                })

    # Single streaming scan over wiki-pages.zip (same exact NFC protocol as E11)
    resolved: dict[tuple[str, int], str] = {}
    decoder = json.JSONDecoder()
    with zipfile.ZipFile(wiki_zip) as archive:
        for member in sorted(archive.namelist()):
            if not member.startswith("wiki-pages/") or not member.endswith(".jsonl"):
                continue
            with archive.open(member) as stream:
                for raw in stream:
                    if not raw.startswith(b'{"id": '):
                        raise ValueError("Unexpected FEVER wiki header format")
                    try:
                        page_id, _ = decoder.raw_decode(raw[7:512].decode("utf-8", errors="ignore"))
                    except json.JSONDecodeError:
                        page_id = json.loads(raw)["id"]
                    nfc_id = unicodedata.normalize("NFC", page_id)
                    if nfc_id not in needed:
                        continue
                    obj = json.loads(raw)
                    sent_map: dict[int, str] = {}
                    for entry in obj.get("lines", "").split("\n"):
                        if not entry:
                            continue
                        parts = entry.split("\t")
                        if len(parts) >= 2 and parts[0].isdigit():
                            sent_map[int(parts[0])] = parts[1]
                    for sid in needed[nfc_id]:
                        if sid in sent_map:
                            resolved[(nfc_id, sid)] = sent_map[sid]

    rows = []
    # Keep deterministic order within cal then test (shuffled per split by seed for balanced prefix stats)
    rec_df = pd.DataFrame(records)
    cal_df = _shuffled(rec_df[rec_df["split"] == "cal"], seed)
    tst_df = _shuffled(rec_df[rec_df["split"] == "test"], seed + 1)
    ordered = pd.concat([cal_df, tst_df], ignore_index=True)

    for idx, r in enumerate(ordered.itertuples(index=False)):
        ev_parts = []
        seen_ptr: set[tuple[str, int]] = set()
        for _, _, page_id, sent_id in groups[r.doc_id]:
            key = (unicodedata.normalize("NFC", page_id), sent_id)
            if key in seen_ptr:
                continue
            seen_ptr.add(key)
            if key not in resolved:
                raise ValueError(f"Missing FEVER evidence sentence for {r.doc_id}: {key}")
            ev_parts.append(f"[{page_id} #{sent_id}] {resolved[key]}")
        evidence_text = "\n".join(ev_parts)
        rows.append({
            "candidate_id": f"fever_supports:{idx:06d}",
            "e11_candidate_id": "",
            "split": r.split,
            "group_id": r.doc_id,
            "left_doc_id": r.doc_id,
            "right_doc_id": "",
            "label": int(r.label),
            "label_status": "gold",
            "source_label_raw": r.source_label_raw,
            "inputs_json": json.dumps(
                {"a": {"claim_text": clean_plain(r.claim_text), "evidence_text": clean_plain(evidence_text)}},
                ensure_ascii=False,
            ),
        })
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("Int8")
    _assert_zero_overlap(df, "fever_supports")
    meta = {
        "id": "fever_supports",
        "dataset": "fever",
        "op": "filter",
        "predicate": cfg["predicate"],
        "bindings": {"a": {"table": "fever_paper_dev_test", "fields": ["claim_text", "evidence_text"]}},
        "e13_reuse_query_id": None,
        "split_rule": "official FEVER paper_dev (6,666 SUPPORTS/REFUTES) -> cal; official paper_test (6,666) -> test",
    }
    return meta, df, [dev_path, test_path, wiki_zip]


def _build_enron(cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame, list[Path]]:
    task_id = cfg["id"]
    e11_qid = cfg["e13_reuse_query_id"]  # enron_entity_sf1000 or enron_pipeline_sf1000
    tbl_path = E11_RUN / "tables/enron_sf1000.parquet"
    dom_path = E11_RUN / f"domains/{e11_qid}.parquet"
    lbl_path = E11_RUN / "labels.parquet"

    tbl = pd.read_parquet(tbl_path).set_index("doc_id")
    dom = pd.read_parquet(dom_path)
    lbl = pd.read_parquet(lbl_path, filters=[("query_id", "=", e11_qid)]).set_index("candidate_id")

    assert len(dom) == 1000
    rows = []
    # dom is already seed=42 shuffled email order; first 500 -> cal, last 500 -> test
    for idx, r in enumerate(dom.itertuples(index=False)):
        split = "cal" if idx < 500 else "test"
        email_text = str(tbl.loc[r.left_doc_id, "email_text"])
        lval = int(lbl.loc[r.candidate_id, "label"])
        rows.append({
            "candidate_id": r.candidate_id,
            "e11_candidate_id": r.candidate_id,
            "split": split,
            "group_id": r.left_doc_id,
            "left_doc_id": r.left_doc_id,
            "right_doc_id": "",
            "label": lval,
            "label_status": "gold",
            "source_label_raw": str(lval),
            "inputs_json": json.dumps({"a": {"email_text": email_text}}, ensure_ascii=False),
        })
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("Int8")
    _assert_zero_overlap(df, task_id)
    meta = {
        "id": task_id,
        "dataset": "enron",
        "op": "filter",
        "predicate": cfg["predicate"],
        "bindings": {"a": {"table": "enron_sf1000", "fields": ["email_text"]}},
        "e13_reuse_query_id": e11_qid,
        "split_rule": "seed=42 shuffled 1,000 Enron emails (shared across entity & pipeline); first 500 cal, last 500 test",
    }
    return meta, df, [tbl_path, dom_path, lbl_path]


def _build_rotowire(cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame, list[Path]]:
    e11_qid = cfg["e13_reuse_query_id"]  # rotowire_points20_sf728
    ltbl_path = E11_RUN / "tables/rotowire_reports_sf728.parquet"
    rtbl_path = E11_RUN / "tables/rotowire_players.parquet"
    dom_path = E11_RUN / f"domains/{e11_qid}.parquet"
    lbl_path = E11_RUN / "labels.parquet"

    ltbl = pd.read_parquet(ltbl_path)
    rtbl = pd.read_parquet(rtbl_path).set_index("doc_id")
    dom = pd.read_parquet(dom_path)
    lbl = pd.read_parquet(lbl_path, filters=[("query_id", "=", e11_qid)]).set_index("candidate_id")

    # ltbl is already seed=42 shuffled 728 reports; first 364 games -> cal, last 364 games -> test
    cal_games = set(ltbl["doc_id"].iloc[:364].tolist())
    test_games = set(ltbl["doc_id"].iloc[364:].tolist())
    assert len(cal_games) == 364 and len(test_games) == 364 and not (cal_games & test_games)
    ltbl_map = ltbl.set_index("doc_id")

    rows = []
    # Preserve exact left_doc_id contiguous grouping order for RadixCache!
    for r in dom.itertuples(index=False):
        split = "cal" if r.left_doc_id in cal_games else "test"
        lrow = lbl.loc[r.candidate_id]
        raw_lbl = None if pd.isna(lrow["label"]) else int(lrow["label"])
        status = "unknown" if raw_lbl is None else "gold"
        rows.append({
            "candidate_id": r.candidate_id,
            "e11_candidate_id": r.candidate_id,
            "split": split,
            "group_id": r.left_doc_id,
            "left_doc_id": r.left_doc_id,
            "right_doc_id": r.right_doc_id,
            "label": raw_lbl,
            "label_status": status,
            "source_label_raw": "unknown" if raw_lbl is None else str(raw_lbl),
            "inputs_json": json.dumps(
                {
                    "a": {"report": str(ltbl_map.loc[r.left_doc_id, "report"])},
                    "b": {"name": str(rtbl.loc[r.right_doc_id, "name"])},
                },
                ensure_ascii=False,
            ),
        })
    df = pd.DataFrame(rows)
    df["label"] = pd.array(df["label"], dtype="Int8")
    _assert_zero_overlap(df, "rotowire_points20")
    meta = {
        "id": "rotowire_points20",
        "dataset": "rotowire",
        "op": "join",
        "predicate": cfg["predicate"],
        "bindings": {
            "a": {"table": "rotowire_reports_sf728", "fields": ["report"]},
            "b": {"table": "rotowire_players", "fields": ["name"]},
        },
        "e13_reuse_query_id": e11_qid,
        "split_rule": "seed=42 shuffled 728 game reports; first 364 games cal, last 364 games test (4,699 pairs, 345 unknown skipped at eval)",
    }
    return meta, df, [ltbl_path, rtbl_path, dom_path, lbl_path]


def _build_esci(cfg: dict[str, Any], seed: int) -> tuple[dict[str, Any], pd.DataFrame, list[Path]]:
    ex_path = DATA_ROOT / "esci/shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
    pr_path = DATA_ROOT / "esci/shopping_queries_dataset/shopping_queries_dataset_products.parquet"

    ex = pd.read_parquet(
        ex_path,
        columns=["example_id", "query", "query_id", "product_id", "product_locale", "esci_label", "small_version", "split"],
    )
    us = ex[(ex["product_locale"] == "us") & (ex["small_version"] == 1)].copy()

    target_cal = int(cfg.get("target_cal_pairs", 5000))
    target_test = int(cfg.get("target_test_pairs", 5000))

    selected_parts = []
    for src_split, out_split, target_n, sp_seed in [
        ("train", "cal", target_cal, seed),
        ("test", "test", target_test, seed + 1),
    ]:
        sub = us[us["split"] == src_split].copy()
        qids = pd.DataFrame({"query_id": sorted(sub["query_id"].unique().tolist())})
        qids_shuf = _shuffled(qids, sp_seed)["query_id"].tolist()
        counts = sub.groupby("query_id").size().to_dict()

        chosen_qids: list[Any] = []
        acc = 0
        for qid in qids_shuf:
            chosen_qids.append(qid)
            acc += int(counts[qid])
            if acc >= target_n:
                break
        q_rank = {qid: i for i, qid in enumerate(chosen_qids)}
        part = sub[sub["query_id"].isin(q_rank)].copy()
        part["q_rank"] = part["query_id"].map(q_rank)
        # Contiguous grouping by query_id (left anchor) for RadixCache reuse!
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

    # Pre-clean product fields once per unique product
    cleaned_prod: dict[str, dict[str, str]] = {}
    for pid, prow in pr_map.iterrows():
        cleaned_prod[str(pid)] = {
            "product_title": clean_plain(prow["product_title"]),
            "product_brand": clean_plain(prow["product_brand"]),
            "product_color": clean_plain(prow["product_color"]),
            "product_bullet_point": strip_html_light(prow["product_bullet_point"]),
            "product_description": strip_html_light(prow["product_description"]),
        }

    rows = []
    for idx, r in enumerate(sel.itertuples(index=False)):
        pid = str(r.product_id)
        if pid not in cleaned_prod:
            raise ValueError(f"Missing ESCI product metadata for {pid}")
        qid_str = f"esci_q_{r.query_id}"
        lbl = 1 if r.esci_label == "E" else 0
        rows.append({
            "candidate_id": f"esci_exact:{idx:06d}",
            "e11_candidate_id": "",
            "split": r.out_split,
            "group_id": qid_str,
            "left_doc_id": qid_str,
            "right_doc_id": f"esci_p_{pid}",
            "label": lbl,
            "label_status": "gold",
            "source_label_raw": str(r.esci_label),
            "inputs_json": json.dumps(
                {
                    "a": {"query": clean_plain(r.query)},
                    "b": cleaned_prod[pid],
                },
                ensure_ascii=False,
            ),
        })
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("Int8")
    _assert_zero_overlap(df, "esci_exact")
    meta = {
        "id": "esci_exact",
        "dataset": "esci",
        "op": "join",
        "predicate": cfg["predicate"],
        "bindings": {
            "a": {"table": "esci_queries_us_small", "fields": ["query"]},
            "b": {
                "table": "esci_products_us_small",
                "fields": [
                    "product_title",
                    "product_brand",
                    "product_color",
                    "product_bullet_point",
                    "product_description",
                ],
            },
        },
        "e13_reuse_query_id": None,
        "split_rule": "official ESCI us small_version=1 train -> cal (~5k pairs by whole query_id) and test -> test (~5k pairs by whole query_id)",
    }
    return meta, df, [ex_path, pr_path]


def build_all_datasets(config_path: Path = DEFAULT_CONFIG, force: bool = False) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    out_dir = REPO_ROOT / cfg["paths"]["dataset_dir"]
    items_dir = out_dir / "items"
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    items_dir.mkdir(parents=True, exist_ok=True)
    tasks_meta: list[dict[str, Any]] = []
    source_paths: dict[str, Path] = {}
    task_stats: dict[str, dict[str, Any]] = {}

    for tcfg in cfg["tasks"]:
        tid = tcfg["id"]
        if tid == "movie_positive":
            meta, df, srcs = _build_movie(tcfg, seed)
        elif tid == "fever_supports":
            meta, df, srcs = _build_fever(tcfg, seed)
        elif tid in ("enron_entity", "enron_pipeline"):
            meta, df, srcs = _build_enron(tcfg)
        elif tid == "rotowire_points20":
            meta, df, srcs = _build_rotowire(tcfg)
        elif tid == "esci_exact":
            meta, df, srcs = _build_esci(tcfg, seed)
        else:
            raise ValueError(f"Unknown task {tid}")

        out_p = items_dir / f"{tid}.parquet"
        df.to_parquet(out_p, index=False)
        for s in srcs:
            source_paths[str(s.relative_to(REPO_ROOT))] = s

        cal = df[df["split"] == "cal"]
        tst = df[df["split"] == "test"]
        cal_known = cal[cal["label"].notna()]
        tst_known = tst[tst["label"].notna()]
        stats = {
            "total": int(len(df)),
            "cal_total": int(len(cal)),
            "cal_labeled": int(len(cal_known)),
            "cal_unknown": int(len(cal) - len(cal_known)),
            "cal_pos": int(cal_known["label"].sum()),
            "cal_pos_rate": float(cal_known["label"].mean()),
            "cal_groups": int(cal["group_id"].nunique()),
            "test_total": int(len(tst)),
            "test_labeled": int(len(tst_known)),
            "test_unknown": int(len(tst) - len(tst_known)),
            "test_pos": int(tst_known["label"].sum()),
            "test_pos_rate": float(tst_known["label"].mean()),
            "test_groups": int(tst["group_id"].nunique()),
            "group_overlap": 0,
            "parquet_sha256": sha256_file(out_p),
        }
        meta["stats"] = stats
        tasks_meta.append(meta)
        task_stats[tid] = stats

    (out_dir / "tasks.json").write_text(
        json.dumps(tasks_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "experiment": cfg["experiment"],
        "version": cfg["version"],
        "seed": seed,
        "total_items": sum(s["total"] for s in task_stats.values()),
        "total_cal": sum(s["cal_total"] for s in task_stats.values()),
        "total_test": sum(s["test_total"] for s in task_stats.values()),
        "tasks": task_stats,
        "source_files": {k: {"bytes": p.stat().st_size} for k, p in sorted(source_paths.items())},
    }
    manifest["dataset_fingerprint"] = hashlib.sha256(
        json.dumps(task_stats, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    m = build_all_datasets(force=True)
    print(json.dumps(m, ensure_ascii=False, indent=2))
