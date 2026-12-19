"""Prepare SemBench Movie Q5–Q7 for system.acquisition without model calls."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

LOCK = Path(__file__).with_name("sembench_movie_sources.json")
SOURCE = Path("references/datasets/sembench-movie")
OUTPUT = Path("runs/e11-dataset-construction/sembench-movie-sf2000-v1")
MOVIE = "ant_man_and_the_wasp_quantumania"
SEED = 20261218
QUERIES = {
    "Q5": ("movie_same", 10),
    "Q6": ("movie_opposite", 10),
    "Q7": ("movie_opposite", None),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_sources(source):
    spec = json.loads(LOCK.read_text())
    for name, expected in spec["sha256"].items():
        if sha(source / name) != expected:
            raise ValueError(f"Source hash mismatch: {name}")
    return spec["commit"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def reviews_by_movie(rows):
    movies = defaultdict(dict)
    for row in rows:
        rid = int(row["reviewId"])
        value = row["reviewText"], row["scoreSentiment"]
        if not value[0].strip() or value[1] not in {"POSITIVE", "NEGATIVE"}:
            raise ValueError(f"Missing text or invalid sentiment for {rid}")
        table = movies[row["id"]]
        if table.setdefault(rid, value) != value:
            raise ValueError(f"Conflicting review ID: {rid}")
    return movies


def audit_gold(folder, rows):
    # Match the query's SQL multiset first, then the evaluator's unordered set.
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE Reviews(id TEXT, reviewId INTEGER, scoreSentiment TEXT)")
        db.executemany("INSERT INTO Reviews VALUES(:id,:reviewId,:scoreSentiment)", rows)
        db.execute("PRAGMA query_only=ON")
        report, truth = {}, {}
        for q in QUERIES:
            sql = (folder / "query/gold_sql" / f"{q}.sql").read_text()
            actual = Counter(db.execute(sql))
            saved = Counter(
                (r["id"], int(r["reviewId1"]), int(r["reviewId2"]))
                for r in read_csv(folder / "raw_results/ground_truth" / f"{q}.csv")
            )
            if saved - actual or (q != "Q7" and saved != actual):
                raise ValueError(f"{q} snapshot disagrees with SQL")
            truth[q] = {(mid, min(a, b), max(a, b)) for mid, a, b in actual}
            report[q] = {
                "sql_rows": actual.total(),
                "source_csv_rows": saved.total(),
                "source_csv_unordered": len({(mid, min(a, b), max(a, b)) for mid, a, b in saved}),
                "source_csv_complete": saved == actual,
                "sql_unordered": len(truth[q]),
            }
        if truth["Q6"] != truth["Q7"]:
            raise ValueError("Q6 and Q7 must share the full set of valid pairs")
        return report, truth
    finally:
        db.close()


def pair_rows(movies, titles):
    for title in titles:
        reviews = movies[title]
        for left, right in combinations(sorted(reviews), 2):
            text_l, sentiment_l = reviews[left]
            text_r, sentiment_r = reviews[right]
            yield (
                (title, left, right),
                {
                    "a": {"review_text": text_l},
                    "b": {"review_text": text_r},
                },
                sentiment_l == sentiment_r,
            )


def emit(out, movies, truth):
    # Keep whole films, avoiding both the evaluation film and Q2–Q4's film.
    titles = sorted(
        set(movies) - {MOVIE, "taken_3"},
        key=lambda x: hashlib.sha256(f"{SEED}|movie|cal|{x}".encode()).digest(),
    )
    cal, count = [], 0
    for title in titles:
        n = len(movies[title])
        cal.append(title)
        count += n * (n - 1) // 2
        if count >= 5000:
            break
    counts = {}
    with (
        (out / "pairs.jsonl").open("w") as data,
        (out / "external.csv").open("w", newline="") as labels,
    ):
        writer = csv.writer(labels)
        writer.writerow(
            [
                "candidate_id",
                "split",
                "movie_id",
                "left_id",
                "right_id",
                "movie_same",
                "movie_opposite",
            ]
        )
        for split, selected in (("cal", cal), ("test", [MOVIE])):
            seen = set()
            for key, inputs, same in pair_rows(movies, selected):
                title, left, right = key
                if key in seen or left >= right:
                    raise ValueError(f"Duplicate or reversed pair: {key}")
                seen.add(key)
                if split == "test" and any(
                    (key in truth[q]) != (same if q == "Q5" else not same) for q in QUERIES
                ):
                    raise ValueError(f"Pair disagrees with SQL: {key}")
                cid = f"{title}:{left}:{right}"
                data.write(
                    json.dumps({"id": cid, "split": split, "inputs": inputs}, ensure_ascii=False)
                    + "\n"
                )
                writer.writerow([cid, split, title, left, right, int(same), int(not same)])
            counts[split] = len(seen)
            if split == "test" and seen != truth["Q5"] | truth["Q6"]:
                raise ValueError("Incomplete evaluation domain")
    return counts, cal


def config(out, name, description):
    path = out / "pairs.jsonl"
    return {
        "dataset": {
            "name": "custom",
            "task_id": name,
            "dataset": "movie",
            "path": str(path),
            "sha256": sha(path),
            "op": "join",
            "predicate": "Reviews {a.review_text} and {b.review_text} express " + description,
            "bindings": {side: {"table": "Reviews", "fields": ["review_text"]} for side in "ab"},
            "shared_alias": "a",
        },
        "models": ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"],
        "structures": {"S0": True, "S1": [4, 8], "S2": [4, 8]},
        "store": str(out / f"{name}.sqlite"),
        "snapshot": str(out / f"{name}-snapshot"),
    }


def build(source, out):
    revision = verify_sources(source)
    folder = source / "files/movie"
    rows = read_csv(folder / "data/sf_2000/Reviews.csv")
    movies = reviews_by_movie(rows)
    audit, truth = audit_gold(folder, rows)
    out.mkdir(parents=True, exist_ok=False)
    counts, cal = emit(out, movies, truth)
    for name, desc in {
        "movie_same": "the same overall sentiment (both positive or both negative).",
        "movie_opposite": "opposite overall sentiments (one positive and the other negative).",
    }.items():
        (out / f"{name}.json").write_text(json.dumps(config(out, name, desc), indent=2) + "\n")
    manifest = {
        "revision": revision,
        "source_lock_sha256": sha(LOCK),
        "builder_sha256": sha(Path(__file__)),
        "seed": SEED,
        "cal_movies": cal,
        "test_movie": MOVIE,
        "test_reviews": len(movies[MOVIE]),
        "pair_counts": counts,
        "sql_audit": audit,
        "contracts": {q: {"task_id": name, "limit": k} for q, (name, k) in QUERIES.items()},
        "sha256": {p.name: sha(p) for p in sorted(out.iterdir())},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), indent=2))
