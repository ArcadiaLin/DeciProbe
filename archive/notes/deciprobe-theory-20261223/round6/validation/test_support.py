"""Read only the pinned Main4 metadata. No requests, candidate reads or policy runs."""

import json
from pathlib import Path

import pytest

from round6.adapters import portable
from round6.statistics.behavior import MissingEvidence
from round6.statistics.mixed_groups import mixed_bounds
from round6.statistics.support import inventory
from system.v2.data import WORKLOAD_TASKS

ROOT = portable.ROOT
pytestmark = pytest.mark.skipif(
    not (ROOT / "metadata/versions.json").is_file(), reason="Main4 metadata unavailable"
)


@pytest.fixture(scope="module")
def report():
    allowed = {
        "SHA256SUMS",
        "metadata/versions.json",
        "metadata/snapshot-manifest.json",
        *(f"metadata/catalog/{t}.json" for t in WORKLOAD_TASKS),
    }
    seen = set()
    read = Path.read_bytes

    def guarded(path):
        name = path.relative_to(ROOT).as_posix()
        assert name in allowed
        seen.add(name)
        return read(path)

    def forbidden(*args, **kwargs):
        pytest.fail("inventory must not open any row or pricing service")

    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(Path, "read_bytes", guarded)
        for name in ("_Rows", "open_cal", "load_surface", "first_cids", "first_group"):
            guard.setattr(portable, name, forbidden)
        doc = inventory()
    assert seen == allowed
    return doc


def test_scope_and_json(report):
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["reference"] == portable.REFERENCE
    assert report["snapshot"] == portable.SNAPSHOT
    assert set(report["tasks"]) == set(WORKLOAD_TASKS)
    s = report["summary"]
    assert s["operators"] == {"filter": 15, "join": 12}
    assert s["reference_n"] == 193177
    assert s["s0"] == {"all_tiers_tasks": 27, "signal_classes_at_cap": 136}
    for row in report["tasks"].values():
        assert row["s0"]["supported"] == list(portable.TIERS)
        assert row["s0"]["map_prior_present"] == list(portable.TIERS[:-1])
        assert 0 < row["reference_rate"] < 1


def test_digest_fails_closed(monkeypatch):
    read = Path.read_bytes
    versions = ROOT / "metadata/versions.json"
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b" " if p == versions else b""))
    with pytest.raises(portable.ProjectionError, match="invalid metadata versions"):
        inventory()


def test_pair_bins_do_not_substitute_pool(report):
    s = report["summary"]["pairs"]
    assert s["tables"] == 27 * 3
    assert s["bins"] == 972 == s["local"] + s["one_class"] + s["empty"]
    assert (s["local"], s["one_class"], s["empty"]) == (736, 117, 119)
    assert s["local_5"] == 602
    assert s["extra_if_pooled"] == 236
    assert (s["bin_classes_at_cap"], s["pool_classes_at_cap"]) == (272, 117)
    for pairs in (t["pairs"] for t in report["tasks"].values()):
        for key, p in pairs.items():
            assert portable.TIERS[-1] not in key
            assert set(p["local"]).isdisjoint(p["extra_if_pooled"])
            assert sorted(p["local"] + p["extra_if_pooled"]) == list(range(12))
            assert p["local"] == [i for i, ns in enumerate(p["bin_points"]) if all(ns)]
    x = report["tasks"]["enron_entity"]
    assert all(not p["local"] and min(p["pool_points"]) for p in x["pairs"].values())


def test_clipped_spans_and_missing_rows(report):
    s = report["summary"]["pairs"]
    assert s["in_platt_span"] == 936
    assert (s["local_in_span"], s["one_class_in_span"], s["empty_in_span"]) == (736, 117, 83)
    assert s["extra_rows_floor_in_span"] == {"1": 113, "5": 768}
    key = "tdec_0p8b->tdec_2b"
    esci = report["tasks"]["esci_substitute"]
    assert esci["pairs"][key]["platt_bin_span"] == [3, 6]
    assert esci["pairs"][key]["local"] == [4, 5]
    # Two different target tiers share a low score, each row has only one Y.
    assert esci["extra_rows_floor_in_span"] == {"1": [2, 2], "5": [10, 10]}
    assert report["tasks"]["eurlex_100159"]["pairs"][key]["platt_bin_span"] == [0, 1]


def test_full_and_mixed(report):
    g = report["summary"]["gates"]
    assert g["whole"] == 208 and g["mixed"] == 224
    assert g["missing_skip_scores"] == 0
    assert g["reference_tables"] == 108 and g["reference_width_guaranteed"] == 103
    assert (
        g["reference_tail_guaranteed"],
        g["reference_tail_possible_only"],
        g["reference_tail_absent"],
    ) == (21, 219, 192)
    for t in report["tasks"].values():
        assert t["gate_thresholds"] == {"theta0": 0.9, "theta1": 0.95, "theta_open": 0.5}
        for key, entry in t["gates"].items():
            k = int(key.split("/")[1])
            assert sorted(entry["whole"] + entry["mixed"]) == list(portable.TIERS)
            by_length = entry["reference_by_length"]
            assert list(map(int, by_length)) == list(range(2, k + 1))
            assert all(0 <= lo <= hi <= entry["reference_n"] for lo, hi in by_length.values())
            assert (
                sum(a for a, _ in by_length.values())
                <= entry["reference_n"]
                <= sum(b for _, b in by_length.values())
            )
    assert report["tasks"]["enron_entity"]["gates"]["S1/8"]["reference_by_length"]["2"] == [0, 0]


@pytest.mark.parametrize(
    ("task", "kind", "ell", "expected"),
    [
        ("amazon_google", "S1", 2, [1, 290]),
        ("amazon_google", "S2", 2, [0, 289]),
        ("esci_irrelevant", "S2", 7, [1, 429]),
        ("movie_same", "S2", 8, [0, 578]),
    ],
)
def test_denominator_matches_t129(report, task, kind, ell, expected):
    row = report["tasks"][task]["gates"][f"{kind}/8"]
    assert row["reference_by_length"][str(ell)] == expected
    cat = portable.load_catalog(task)
    stats = cat.structure(kind, cat.ref_tier, 8)
    # Neutral coefficients only. This checks the denominator, with no policy valuation.
    args = (stats, ell, [0] * (ell + 1), [0, 0, 0])
    if expected[0] == 0:
        with pytest.raises(MissingEvidence, match="no guaranteed groups"):
            mixed_bounds(*args)
    else:
        b = mixed_bounds(*args)
        assert [b.min_groups, b.max_groups] == expected


def test_rules_are_neither_occupancy_nor_a_paid_view(report):
    s = report["summary"]["routing"]
    assert s == {
        "free_specs": 81,
        "free_rules": 67,
        "bm25_tasks": 25,
        "keyword_tasks": 23,
        "no_free_rule_tasks": 2,
        "bge_specs_only_tasks": 11,
    }
    rows = report["tasks"]
    assert rows["movie_negative"]["routing"]["free_arity_upper"]["bm25"] == [2]
    enron = rows["enron_entity"]["routing"]
    assert enron["specs"]["bm25"] == 2 and enron["free_arity_upper"]["bm25"] == [4]
    assert enron["bge_specs_only"] == 1
    assert {
        task for task, r in rows.items() if not any(r["routing"]["free_arity_upper"].values())
    } == {"go_grief", "go_emotion"}
