"""Cross-check the diagnostic against previously sealed inputs, from repo root."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from checks import selftest
from library import SEEDS, A, C, N, group, read, reader, sha, to_int

from experiments.v3_unified.common import records
from experiments.v3_unified.results import verify as verify_seals


def near(x, y):
    assert abs(float(x) - float(y)) < 1e-7, (x, y)


def inputs():
    _, key = verify_seals(C)
    print("C plan and replay locks", key)
    for d in (A, C):
        for filename, signature in read(d / "manifest.json")["code"].items():
            assert sha(Path(filename)) == signature
    counts = Counter()
    for split in ("cal", "test"):
        table = {(r["task"], r["cell"], r["program"]): r for r in reader(A / (split + ".csv"))}
        for task in sorted({key[0] for key in table}):
            for (cell, program), paths in group(
                records(A / (split + "-" + task + ".jsonl.gz")), "cell", "program"
            ).items():
                assert sorted(p["seed"] for p in paths) == list(SEEDS)
                x = table.pop((task, cell, program))
                paid = [p for p in paths if p["status"] == "frozen"]
                assert int(x["executed"]) == len(paid)
                if len(paid) == N:
                    assert to_int(x["mean_ns"]) == sum(p["cost_ns"] for p in paid)
                    for label in ("ref", "gold") if split == "test" else ("ref",):
                        for name in ("loss", "u", "m", "fp", "tp"):
                            assert to_int(x[label + "_" + name]) == sum(
                                p[label][name] for p in paid
                            )
                    assert (x["qualified"] == "True") == (
                        not x["epsilon"] or to_int(x["ref_loss"]) <= float(x["epsilon"]) * N + 1e-8
                    )
                else:
                    assert x["qualified"] == "False" and not x["ref_u"]
                counts[split] += len(paths)
        assert not table
    assert counts == {"cal": 51840, "test": 51840}
    print("A aggregates vs raw rows", dict(counts))


def checksums(root):
    sign = read(root / "checksums.json")
    for part in ("artifacts", "source", "tables"):
        base = {"artifacts": Path("."), "source": Path(__file__).resolve().parent, "tables": root}[
            part
        ]
        for filename, expected in sign[part].items():
            assert sha(base / filename) == expected, filename
    for filename, expected in read(root / "manifest.json")["files"].items():
        assert sha(Path(filename)) == expected
    print("Signed tables", len(sign["tables"]))


def tables(root):
    def rows(name):
        return reader(root / (name + ".csv"))

    audit = rows("C_identification")
    assert len(audit) == 756 and sum(int(r["tested"]) for r in audit) == 7706
    assert sum(int(r["eligible"]) for r in audit) == 22643
    for name in ("A_value", "C_value"):
        for r in rows(name):
            assert float(r["G"]) >= 0 and float(r["R"]) >= 0 and float(r["R_base"]) >= 0
            near(r["net"], float(r["G"]) - float(r["R"]) + float(r["R_base"]))
            near(r["above_best_baseline"], float(r["G"]) - float(r["R"]))
            if float(r["G"]) > 0:
                near(2 * float(r["win_eta"]), r["G"])
    a = [r for r in rows("A_value") if r["pool"] == "all"]
    for name, count, found in [("tiers_vs_08", 132, 118), ("stripe_vs_singles", 48, 10)]:
        sub = [r for r in a if r["comparison"] == name]
        assert len(sub) == 243
        assert sum(float(r["G"]) > 0 for r in sub) == count
        assert sum(r["win_captured"] == "True" for r in sub) == found
    ref = {(r["task"], r["case"]): r for r in rows("C_value") if r["pool"] == "all"}
    for item in rows("C_common"):
        base = ref[item["task"], item["case"]]
        scale = 1 if item["case"] == "limit" else 1000 / int(item["n"])
        near(float(item["G"]) * scale, base["G"])
        assert float(item["max_hi"]) + 1e-8 >= float(item["G"])
        for p in (1, 5, 10, 100):
            assert float(item[f"p{p}_min_lo"]) <= float(item["G"]) + 1e-8
    for prefix in ("C", "model"):
        for row in rows(prefix + "_tests"):
            d = int(row["d"])
            assert int(row["low_raw"]) <= d <= int(row["high_raw"])
            if row["lower_k"]:
                assert (
                    int(row["lower_k"])
                    <= int(row["upper_unique"])
                    <= int(row["strict_upper_unique"])
                )
                assert int(row["lower_ns"]) <= int(row["upper_ns"])
                assert (
                    float(row["upper_prev"]) > 0.05 - 1e-10
                    and float(row["upper_risk"]) < 0.05 + 1e-10
                )
            if prefix == "model":
                near(
                    float(row["common"]) + float(row["new"]) + float(row["removed"]),
                    row["difference"],
                )
                near(float(row["supply"]) + float(row["correction"]), row["difference"])
        for row in rows(prefix + "_witnesses"):
            assert (
                float(row["lower_prev"]) > 0.05 - 1e-10 and float(row["lower_risk"]) < 0.05 + 1e-10
            )
    t = [
        r
        for r in rows("routing")
        if r["grades"] == "T0123" and r["order"] == "both" and r["weight"] == "task"
    ]
    assert len(t) == 9 and all(float(r["ref_drop_min"]) > 0 for r in t)
    assert sum(float(r["gold_vs_best"]) > 0 for r in t) == 3
    # Cross-check the surprising cap result directly in A, without routing.py.
    raw = lambda path: [r for r in reader(path) if r["cell"] == "limit-60" and len(r["tiers"]) == 1]
    test = group(raw(A / "test.csv"), "task")
    cal = group(raw(A / "cal.csv"), "task")
    gaps = []
    for (task,), arms in test.items():
        true_top = max(float(r["ref_u"]) for r in arms)
        upper = max(float(r["gold_u"]) for r in arms if float(r["ref_u"]) == true_top)
        pick = min(
            (r for r in cal[task,] if r["tiers"] == "1"),
            key=lambda r: (-float(r["ref_u"]), float(r["mean_ns"]), r["program"]),
        )
        value = next(float(r["gold_u"]) for r in arms if r["program"] == pick["program"])
        gaps.append(upper - value)
    near(fmean(gaps), next(r["on_ref_max_vs_locked"] for r in t if r["cell"] == "limit-60"))
    print(
        "Best possible gold among 9B-optimal single-tier plans vs fixed 2B, LIMIT-60", fmean(gaps)
    )
    print("All opportunity, cost, scope and sample checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    selftest()
    checksums(opts.out)
    inputs()
    tables(opts.out)
