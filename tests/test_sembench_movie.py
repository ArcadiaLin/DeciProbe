"""Check SemBench source reconciliation and model input isolation."""

import csv
import importlib
import json

import pytest

movie = importlib.import_module("experiments.e11-dataset-construction.build_sembench_movie")


def test_pair_identity_and_conflicting_review():
    row = {"id": "film", "reviewId": "3", "reviewText": "Nice", "scoreSentiment": "POSITIVE"}
    other = row | {"reviewId": "2", "reviewText": "Bad", "scoreSentiment": "NEGATIVE"}
    movies = movie.reviews_by_movie([row, row, other])
    assert list(movie.pair_rows(movies, ["film"])) == [
        (("film", 2, 3), {"a": {"review_text": "Bad"}, "b": {"review_text": "Nice"}}, False)
    ]
    with pytest.raises(ValueError, match="Conflicting"):
        movie.reviews_by_movie([row, row | {"scoreSentiment": "NEGATIVE"}])


@pytest.mark.skipif(not (movie.SOURCE / "clapper-v4.zip").exists(), reason="local SemBench source")
def test_sf2000_queries(tmp_path):
    out = tmp_path / "build"
    report = movie.build(movie.SOURCE, out)
    assert report["pair_counts"] == {"test": 8128, "cal": 5022}
    audit = report["sql_audit"]
    assert audit["Q5"]["sql_unordered"] == 4036
    assert audit["Q6"]["sql_unordered"] == audit["Q7"]["sql_unordered"] == 4092
    assert audit["Q7"]["source_csv_unordered"] == 1804
    assert not audit["Q7"]["source_csv_complete"]
    assert report["contracts"]["Q6"] == {"task_id": "movie_opposite", "limit": 10}
    assert report["contracts"]["Q7"] == {"task_id": "movie_opposite", "limit": None}
    assert movie.MOVIE not in report["cal_movies"]
    ids = set()
    with (out / "pairs.jsonl").open() as rows, (out / "external.csv").open() as labels:
        for line, truth in zip(rows, csv.DictReader(labels), strict=True):
            item = json.loads(line)
            assert set(item) == {"id", "inputs", "split"}
            assert set(item["inputs"]) == {"a", "b"}
            assert all(set(r) == {"review_text"} for r in item["inputs"].values())
            assert item["id"] == truth["candidate_id"] and item["id"] not in ids
            ids.add(item["id"])
            assert int(truth["movie_same"]) + int(truth["movie_opposite"]) == 1
            assert (truth["movie_id"] == movie.MOVIE) == (item["split"] == "test")
