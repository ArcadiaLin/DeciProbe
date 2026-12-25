"""Check the preserved aggregates without reopening raw labels or running a policy."""

import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs/experiments"
TABLES = REPORTS / "unified/tables"
STUDIES = ROOT / "experiments/diagnostics"


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_catalog_covers_preserved_materials():
    catalog = (REPORTS / "catalog.md").read_text()
    entries = rows(ROOT / "archive/evidence.csv")
    assert (
        len({e["view"] for e in entries}) == len({e["original"] for e in entries}) == len(entries)
    )
    counts = Counter(e["kind"] for e in entries)
    assert counts == {"md": 183, "csv": 84, "png": 73, "svg": 2, "html": 8, "json": 10, "txt": 2}
    for entry in entries:
        path = ROOT / entry["view"]
        assert path.resolve().is_relative_to(ROOT) and path.is_file(), path
        if entry["kind"] in {"md", "html"}:
            assert f"]({path.relative_to(REPORTS, walk_up=True)})" in catalog, path
            assert f"`{entry['original']}`" in catalog, path
        # Markdown was retargeted. Its source digest belongs to the archive commit.
        if entry["format"] == "markdown":
            assert entry["revision"] in {"03fe46d", "3a9f7d9", "e899d63"}
            continue
        content = path.read_bytes()
        if entry["format"] == "gzip":
            content = gzip.decompress(content)
        elif entry["format"] == "html-wrapper":
            content = content.split(b"<!-- begin original -->\n")[1].split(
                b"<!-- end original -->"
            )[0]
        else:
            assert entry["format"] == "raw"
        assert hashlib.sha256(content).hexdigest() == entry["sha256"], path


def test_diagnostic_tables_match_the_original_study_manifests():
    opportunity = STUDIES / "opportunity/data"
    gemini = STUDIES / "gemini"
    manifests = (
        (opportunity, opportunity / "checksums.json", "tables", 18),
        (gemini / "data", gemini / "provenance.json", "tables", 20),
        (gemini / "secondary", gemini / "provenance.json", "secondary", 9),
    )
    for directory, manifest, key, size in manifests:
        locked = json.loads(manifest.read_bytes())[key]
        assert len(locked) == size
        for name, digest in locked.items():
            path = directory / name
            data = (
                path.read_bytes()
                if path.exists()
                else gzip.decompress(Path(f"{path}.gz").read_bytes())
            )
            assert hashlib.sha256(data).hexdigest() == digest, path


def test_development_outcomes_and_unresolved_cells_are_preserved():
    cells = rows(TABLES / "cells.csv")
    tasks = {r["task"] for r in cells}
    cases = ("bal", "joint", "limit", "cold", "transfer", "logical", "direct")
    pools = ("all", "08_4", "08_9", "2_9")
    assert len(tasks) == 27 and len({r["source"] for r in cells}) == 12
    observed = Counter((r["task"], r["case"], r["pool"]) for r in cells)
    assert observed == Counter(itertools.product(tasks, cases, pools))
    assert any(r["status"] == "unresolved" and not r["selected"] for r in cells)
    full = [r for r in cells if r["pool"] == "all"]
    balanced = [r for r in full if r["case"] == "bal"]
    for key, counts in (("ref_u", (18, 3, 6)), ("gold_u", (15, 3, 9))):
        diffs = [float(r[f"selected_{key}"]) - float(r[f"baseline_{key}"]) for r in balanced]
        assert (
            sum(d > 1e-8 for d in diffs),
            sum(abs(d) <= 1e-8 for d in diffs),
            sum(d < -1e-8 for d in diffs),
        ) == counts
    for case, counts in (("logical", (8, 12)), ("direct", (9, 12))):
        subset = [r for r in full if r["case"] == case]
        assert (
            tuple(sum(r[f"{p}_met"] == "True" for r in subset) for p in ("selected", "baseline"))
            == counts
        )
    routes = [r for r in rows(TABLES / "routing.csv") if r["pool"] == "all"]
    assert len(routes) == 135 and sum(r["switch"] == "True" for r in routes) == 70


def test_opportunity_accounting_and_the_two_different_comparators():
    records = rows(STUDIES / "opportunity/data/A_value.csv")
    for r in records:
        net = float(r["G"]) - float(r["R"]) + float(r["R_base"])
        assert math.isclose(net, float(r["net"]), abs_tol=1e-8)
    for comparison, counts in (("tiers_vs_08", (132, 118)), ("stripe_vs_singles", (48, 10))):
        full = [r for r in records if r["pool"] == "all" and r["comparison"] == comparison]
        assert len(full) == 243
        assert (
            tuple(sum(float(r[k]) > 1e-8 for r in full) for k in ("G", "above_best_baseline"))
            == counts
        )


def test_matched_teacher_cost_and_secondary_local_control():
    root = STUDIES / "gemini"
    fees = rows(root / "data/fees.csv")
    tasks = {r["task"] for r in fees}
    assert len(tasks) == 11
    assert Counter((r["task"], r["teacher"]) for r in fees) == Counter(
        itertools.product(tasks, ("G1", "G2"))
    )
    assert all(int(r["attempts"]) == int(r["ok"]) == 256 for r in fees)
    assert sum(Decimal(r["usd"]) for r in fees) == Decimal("0.2037851")
    means = {
        r["cell"]: round(float(r["mean"]), 2)
        for r in rows(root / "data/comparison.csv")
        if (r["track"], r["baseline"], r["target"]) == ("matched", "9H.256", "G2H.256")
    }
    assert means["hp-30"] == 13.63 and means["limit-60"] == -8.2
    secondary = [
        r
        for r in rows(root / "secondary/paired_mean.csv")
        if (r["cell"], r["base"], r["teacher"]) == ("hp-30", "9H.256", "9S.256")
    ]
    assert len(secondary) == 1 and round(float(secondary[0]["mean"]), 2) == 15.22


def test_slice3_test_table_excludes_the_calibration_paths():
    records = rows(REPORTS / "mechanisms/tables/slice3-results.csv")
    assert {r["case"] for r in records} == set("ABCDEFGH")
    assert {r["task"] for r in records} == {"movie_opposite", "amazon_google", "esci_exact"}
    assert len(records) == 114
    assert sum(int(r["seeds"]) for r in records) == 570


def test_independent_audit_matches_every_reported_plan_and_bill():
    plan = json.loads((TABLES / "C-audit-plan.json").read_bytes())
    audit = json.loads((TABLES / "C-audit.json").read_bytes())
    assert plan["stages"] == {s: audit["stages"][s] for s in ("cal", "plan")}
    assert audit["stages"]["test"]["counts"] == {"cells": 756, "programs": 7706, "frozen": 38530}
    cells = {(r["task"], r["case"], r["pool"]): r for r in rows(TABLES / "cells.csv")}
    for item in audit["pairs"]:
        row = cells.pop((item["task"], item["case"].split("-")[0], item["pool"]))
        assert item["selection"] == row["status"]
        assert float(row["cap_s"]) == item["cap"] / 1e9
        for side in ("selected", "baseline"):
            arm = item[side]
            if arm is None:
                assert not row[side] and not row[f"{side}_met"]
                continue
            assert arm["program"] == row[side]
            assert str(arm["qualifies"]) == row[f"{side}_met"]
            for field in ("ref_u", "gold_u", "spent_ns", "tune_ns"):
                scale = 1e9 if field.endswith("_ns") else 1
                reported = float(row[side + "_" + field.replace("_ns", "_s")])
                assert math.isclose(reported, arm["mean_" + field] / scale, rel_tol=0, abs_tol=1e-9)
    assert not cells
