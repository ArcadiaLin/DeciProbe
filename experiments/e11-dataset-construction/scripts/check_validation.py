"""Audit the frozen slices against source IDs/labels and model input boundaries."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
from build_validation import DEFAULT_OUTPUT, validate  # noqa: E402
from preview import DATA_ROOT, STRETTO_FILES, STRETTO_LABELS  # noqa: E402
from validation_dataset import ValidationDataset  # noqa: E402


def audit(root: Path) -> dict:
    result = validate(root)
    dataset = ValidationDataset(root)
    movie = pd.read_csv(STRETTO_LABELS / "movie/movie_reviews_huge.csv").set_index("_index_reviews")
    enron = pd.read_csv(STRETTO_LABELS / "emails/enron-eval.csv").set_index("_index_emails")
    rotowire = pd.read_csv(STRETTO_LABELS / "rotowire/rotowire_players_ground_truth.csv").set_index(["_index_reports", "_index_players"])
    fever = {r["id"]: r for line in (DATA_ROOT / "fever/shared_task_dev.jsonl").read_text().splitlines()
             if (r := json.loads(line))}
    source_movie = pd.read_csv(STRETTO_FILES / "reviews_10000.csv")
    biodex_test = pd.concat([pd.read_parquet(path, columns=["pmid", "reactions"])
                            for path in sorted((DATA_ROOT / "biodex-reactions/data").glob("test-*.parquet"))])
    biodex_terms = {f"biodex_pmid_{row.pmid}": set(row.reactions.split(", "))
                    for row in biodex_test.itertuples()}
    train_frequency = Counter()
    for path in sorted((DATA_ROOT / "biodex-reactions/data").glob("train-*.parquet")):
        for value in pd.read_parquet(path, columns=["reactions"]).reactions:
            train_frequency.update(set(value.split(", ")))
    expected_vocabulary = sorted(train_frequency, key=lambda name: (-train_frequency[name], name))[:100]
    actual_vocabulary = pd.read_parquet(root / "tables/biodex_reactions_sf100.parquet")
    assert set(actual_vocabulary.name) == set(expected_vocabulary), "Vocabulary must depend only on train"
    # Cross-check the permutation against the official primitive, independent of stored selections.
    expected = source_movie.sample(frac=1.0, replace=False, random_state=42).index.tolist()
    for size in (100, 1000):
        actual = pd.read_parquet(root / f"tables/movie_sf{size}.parquet")
        assert actual.source_row.tolist() == expected[:size], "SemCEB permutation mismatch"
    for query_id, query in dataset.queries.items():
        refs = dataset.references(query_id)
        left = pd.read_parquet(root / f"tables/{query['bindings']['a']['table']}.parquet").set_index("doc_id")
        reaction_names = (pd.read_parquet(root / f"tables/{query['bindings']['b']['table']}.parquet")
                          .set_index("doc_id").name.to_dict()) if query_id.startswith("biodex_") else {}
        for row in refs.itertuples(index=False):
            record = left.loc[row.left_doc_id]
            if query_id.startswith("movie_"):
                field = "is_positive" if "_positive_" in query_id else "is_negative"
                assert row.label == movie.loc[record.source_row, field]
            elif query_id.startswith("enron_"):
                source = enron.loc[record.source_row]
                if query["stage"] == "conditional_second" and not source.mentions_entity:
                    assert pd.isna(row.label), "Out-of-branch Enron labels must stay unknown"
                else:
                    field = "mentions_entity" if query["stage"] == "first" else "fraudulent"
                    assert row.label == source[field]
            elif query_id.startswith("fever_"):
                source = fever[record.claim_id]
                assert source["label"] in {"SUPPORTS", "REFUTES"}
                assert row.label == int(source["label"] == query["reference"]["positive_value"])
                assert record.evidence_text, "Evidence bundle must not be empty"
            elif query_id.startswith("rotowire_"):
                player_index = int(row.right_doc_id.rsplit("_", 1)[1])
                points = rotowire.loc[(record.source_row, player_index), "Points"]
                if pd.isna(points):
                    assert pd.isna(row.label), "Missing Points must stay unknown"
                else:
                    assert row.label == int(points >= 20)
            elif query_id.startswith("biodex_"):
                assert row.label == int(reaction_names[row.right_doc_id] in biodex_terms[row.left_doc_id])
        # Check every model-facing candidate, including the full Cartesian Join.
        count = 0
        for candidate in dataset.iter_inputs(query_id):
            for alias, fields in candidate["inputs"].items():
                assert set(fields) == set(query["bindings"][alias]["fields"])
                assert not any(key in fields for key in ("label", "source_label", "Points", "reactions", "is_positive", "fraudulent"))
            count += 1
        assert count == len(refs)
    summary = dataset.summary.set_index("query_id")
    assert summary.loc["rotowire_points20_sf728", "unknown"] == 345
    assert summary.loc["rotowire_points20_sf728", "labeled"] == 4354
    assert summary.loc["enron_entity_sf1000", "positives"] == 79
    assert summary.loc["enron_pipeline_sf1000", "positives"] == 50
    assert summary.loc["enron_nonnews_sf1000", "unknown"] == 921
    assert summary.loc["biodex_reaction_sf100", "candidates"] == 10000
    return {**result, "source_alignment": "passed", "nested_sampling": "passed", "model_field_boundary": "passed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), ensure_ascii=False, indent=2))
