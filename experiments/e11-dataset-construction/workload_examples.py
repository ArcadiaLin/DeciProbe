"""Source-backed construction examples, not a frozen evaluation workload."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

import pandas as pd
import pyarrow.parquet as pq

from preview import DATA_ROOT, REPO_ROOT, STRETTO_FILES, STRETTO_LABELS, biodex_splits, read_enron


def example(query_id: str, op: str, predicate: str, inputs: dict, label: int, source: dict) -> dict:
    return {"query_id": query_id, "op": op, "predicate": predicate, "inputs": inputs,
            "reference_label": label, "source": source,
            "status": "illustrative construction; not a frozen experiment"}


def build_preview() -> dict:
    sizes = biodex_splits().groupby("split")["rows"].sum().to_dict()
    movie = pd.read_csv(STRETTO_FILES / "reviews_10000.csv")
    movie_labels = pd.read_csv(STRETTO_LABELS / "movie/movie_reviews_huge.csv")
    email_labels = pd.read_csv(STRETTO_LABELS / "emails/enron-eval.csv")
    reports = pd.read_csv(STRETTO_FILES / "reports.csv")
    players = pd.read_csv(STRETTO_FILES / "players.csv")
    player_labels = pd.read_csv(STRETTO_LABELS / "rotowire/rotowire_players_ground_truth.csv")
    scored = player_labels.loc[player_labels["Points"].notna()]
    fever_counts = {}
    fever_example = None
    for split, filename in [("train", "train.jsonl"), ("dev", "shared_task_dev.jsonl")]:
        counts = Counter()
        with (DATA_ROOT / "fever" / filename).open() as stream:
            for line in stream:
                record = json.loads(line)
                counts[record["label"]] += 1
                if split == "dev" and record["id"] == 137334:
                    fever_example = record
        fever_counts[split] = dict(counts)

    summary = [
        {"dataset": "BioDEX Join", "source_units": f"{sum(sizes.values()):,} articles",
         "candidate_units": "18,678 × L pairs; test: 4,249 × L (L not finalized)",
         "reference_coverage": "Article-level reaction annotations; canonical label table pending",
         "known_positive": None, "known_negative": None},
        {"dataset": "Movie sentiment Filter", "source_units": f"{len(movie):,} reviews",
         "candidate_units": "10,000 rows per query",
         "reference_coverage": "Source sentiment labels; predicate alignment still needs review",
         "known_positive": int(movie_labels["is_positive"].sum()),
         "known_negative": int(movie_labels["is_negative"].sum())},
        {"dataset": "Enron scheme Filter", "source_units": f"{len(email_labels):,} emails",
         "candidate_units": "1,000 rows; 79 reach second filter; 50 final positives",
         "reference_coverage": "mentions_entity; fraudulent is used on the surviving branch",
         "known_positive": int(email_labels["mentions_entity"].sum()),
         "known_negative": int(len(email_labels) - email_labels["mentions_entity"].sum())},
        {"dataset": "Rotowire score Join", "source_units": f"{len(reports):,} reports × {len(players):,} players",
         "candidate_units": f"{len(reports) * len(players):,} full pairs; {len(scored):,} pairs with known Points",
         "reference_coverage": f"{len(player_labels):,} annotated relations; {player_labels.Points.isna().sum()} missing Points stay unknown",
         "known_positive": int((scored["Points"] >= 20).sum()),
         "known_negative": int((scored["Points"] < 20).sum())},
        {"dataset": "FEVER evidence Filter", "source_units": "145,449 train / 19,998 dev claims",
         "candidate_units": "SUPPORTS+REFUTES: 109,810 train / 13,332 dev; evidence resolution pending",
         "reference_coverage": "One complete source evidence group per claim; do not label arbitrary claim-page pairs",
         "known_positive": fever_counts["dev"]["SUPPORTS"],
         "known_negative": fever_counts["dev"]["REFUTES"]},
    ]

    # Find one unambiguous single-label source record; no comma splitting of the vocabulary.
    article = None
    article_file = None
    for path in sorted((DATA_ROOT / "biodex-reactions/data").glob("train-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["pmid", "title", "abstract", "reactions"]):
            for record in batch.to_pylist():
                if record["pmid"] == "25642114":
                    article, article_file = record, path
                    break
            if article is not None:
                break
        if article is not None:
            break
    if article is None or article["reactions"] != "Neuroleptic malignant syndrome":
        raise ValueError("BioDEX source example changed.")
    examples = [example(
        "illustration_biodex_join", "join",
        "The article {a.abstract} reports an adverse reaction corresponding to {r.name}.",
        {"left": {"doc_id": "biodex_pmid_25642114", "abstract": article["abstract"]},
         "right": {"doc_id": "illustration_reaction_nms", "name": article["reactions"]}},
        1, {"file": str(article_file.relative_to(REPO_ROOT)), "pmid": article["pmid"],
            "label_field": "reactions", "label_basis": "source supplied reaction annotation"})]

    index = 1
    ml = movie_labels.loc[movie_labels["_index_reviews"] == index].iloc[0]
    examples.append(example(
        "illustration_movie_filter", "filter",
        "The review {review_text} expresses an overall positive opinion of the movie.",
        {"record": {"doc_id": f"movie_review_row_{index}", "review_text": movie.iloc[index]["reviewtext"]}},
        int(ml["is_positive"]), {"source_row": index, "label_file": "movie/movie_reviews_huge.csv",
                               "label_field": "is_positive", "label_basis": "source sentiment label"}))

    mail = read_enron(63)
    examples.append(example(
        "illustration_email_filter", "filter",
        "The email {email_text} refers to a fraudulent Enron scheme or entity (e.g. Raptor or LJM).",
        {"record": {"doc_id": "enron_row_63", "email_text": mail["raw_email"]}},
        int(mail["mentions_entity"]), {"filename": mail["filename"], "label_field": "mentions_entity",
                                     "conditional_final_label": int(mail["fraudulent"]),
                                     "note": "The second non-news filter is defined only on first-filter survivors."}))

    rl = scored.iloc[0]
    ri, pi = int(rl["_index_reports"]), int(rl["_index_players"])
    examples.append(example(
        "illustration_rotowire_join", "join",
        "The report {r.report} states that player {p.name} scored at least 20 points in this game.",
        {"left": {"doc_id": f"rotowire_report_row_{ri}", "report": reports.iloc[ri]["report"]},
         "right": {"doc_id": f"rotowire_player_row_{pi}", "name": players.iloc[pi]["name"]}},
        int(rl["Points"] >= 20), {"report_row": ri, "player_row": pi, "points": float(rl["Points"]),
                               "label_basis": "threshold derived from supplied Points annotation",
                               "domain": "Only annotated report-player relations with nonmissing Points"}))

    if fever_example is None:
        raise ValueError("FEVER claim 137334 not found.")
    evidence = fever_example["evidence"][0]
    target_ids = {e[2] for e in evidence}
    pages = {}
    with zipfile.ZipFile(DATA_ROOT / "fever/wiki-pages.zip") as archive:
        for member in archive.infolist():
            if not member.filename.startswith("wiki-pages/") or not member.filename.endswith(".jsonl"):
                continue
            with archive.open(member) as stream:
                for line in stream:
                    if not any(page_id.encode() in line for page_id in target_ids):
                        continue
                    page = json.loads(line)
                    if page.get("id") in target_ids:
                        pages[page["id"]] = page
                    if pages.keys() >= target_ids:
                        break
            if pages.keys() >= target_ids:
                break
    bundle = []
    for _, _, page_id, sentence_id in evidence:
        lines = dict((int(parts[0]), parts[1]) for line in pages[page_id]["lines"].splitlines()
                     if len(parts := line.split("\t")) > 1 and parts[0].isdigit())
        bundle.append({"page_id": page_id, "sentence_id": sentence_id, "text": lines[sentence_id]})
    examples.append(example(
        "illustration_fever_filter", "filter",
        "The evidence {evidence_text} supports the claim {claim_text}.",
        {"record": {"doc_id": "fever_claim_137334", "claim_text": fever_example["claim"],
                    "evidence_text": "\n".join(s["text"] for s in bundle)}},
        1, {"claim_id": fever_example["id"], "original_label": fever_example["label"],
            "evidence_group": 0, "evidence_sentences": bundle}))

    return {"status": "illustrative examples only; no new frozen splits or complete label sets",
            "summary": summary, "biodex_split_sizes": sizes, "fever_original_labels": fever_counts,
            "examples": examples,
            "movie_same_id_diagnostic": {
                "full_directed_nonself_pairs": len(movie) * (len(movie) - 1),
                "same_movie_id_pairs": int((movie["id"].value_counts().pipe(lambda s: s * (s - 1))).sum()),
                "note": "A hidden movie ID equality is not proof that review text establishes the same movie."}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_preview()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {len(result['examples'])} source-backed examples: {args.output}")


if __name__ == "__main__":
    main()
