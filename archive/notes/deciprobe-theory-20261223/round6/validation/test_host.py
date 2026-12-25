"""End-to-end, no live service. One real test reads aggregate metadata only."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from round6.adapters.portable import ROOT
from round6.contracts.config import wire
from round6.examples import presets
from round6.host import query, verify_document
from round6.statistics.surface import surface


@pytest.mark.parametrize("name", ("route", "paid", "coverage", "anchors", "common"))
def test_preview_equals_dispatch_and_frozen_receipts_are_checkable(name):
    doc = presets()[name]
    preview = query(doc)
    assert preview["target_reads"] == 0 and preview["status"] == "READY"
    result = query(doc, execute=True, detail=True, trace=True)
    rec = result["result"]
    assert rec["trace_check"] == "passed" and rec["valid"]
    first = preview["proposal"]["opening"]
    wave = rec["waves"][0]
    assert first["phase"] == wave["phase"]
    if name == "paid":
        assert first["reserve_ns"] == wave["charged_ns"] == 2_000_000_000
        assert rec["stats"]["access"]["paid_buckets"]
    else:
        for key in ("reserve_ns", "follow_ns", "keys"):
            assert first[key] == wave[key]
    if name == "anchors":
        assert rec["stats"]["map"] and rec["stats"]["anchors"] == 4
        assert rec["audit"]["status"] == "BOUND"
        assert rec["stats"]["frozen_after_wave"] < len(rec["waves"])
    restored = json.loads(json.dumps(wire(result), ensure_ascii=False, allow_nan=False))
    assert verify_document(restored)["target_reads"] == 0
    restored["result"]["spent_ns"]["exec"] += 1
    with pytest.raises(ValueError, match="summary"):
        verify_document(restored)


def test_deployment_uses_one_world_only_and_keeps_optimization_costs_separate():
    doc = presets()["protect"]
    doc["risk"]["plans"] = ["adaptive_fixed_2b", "only_tdec_2b", "route"]
    a = query(doc)
    b = query(doc | {"source": doc["source"] | {"seed": 1101}})
    assert a["portfolio"]["selection"] == b["portfolio"]["selection"]
    assert a["target_reads"] == b["target_reads"] == 0
    x = query(doc, execute=True, detail=True)
    assert x["selected"] == a["selected"]
    assert len(x["portfolio"]["rows"]) == 9
    assert x["target_reads"] == 16
    json.dumps(wire(x), allow_nan=False)
    doc["risk"] = {
        "plans": ["only_tdec_2b"],
        "scenarios": [{"seed": 17}, {"seed": 18}],
        "mode": "expected",
        "probabilities": ["2/3", "1/3"],
    }
    x = query(doc, execute=True, trace=True)
    assert x["selected"] == "only_tdec_2b"
    assert verify_document(x)["valid"]
    changed = deepcopy(x)
    changed["job"]["contract"]["query"]["l_fp"] = 1.5
    with pytest.raises(ValueError):
        verify_document(changed)


def test_unavailable_model_and_operational_failures_are_not_empty_negatives():
    d = presets()["unknown"]
    x = query(d, execute=True)
    assert x["status"] == "B1_NO_COMMON_POLICY" and not x["target_reads"]
    assert query(d | {"unrestricted": False})["status"] == "NO_CERTIFICATE"
    doc = presets()["route"]
    doc["query"]["budgets"] = {"total": 10, "tune_share": 0.4}
    doc["source"]["ratio"] = 1.01
    result = query(doc, execute=True, trace=True)
    assert result["status"] == "PRICE_BREACH" and not verify_document(result)["valid"]
    for change in ({"unknown": 1}, {"risk": {}, "strategy": "route"}, {"source": {"kind": "test"}}):
        with pytest.raises(ValueError):
            query(doc | change)
    with pytest.raises(TypeError):
        query(doc | {"controls": {"tiers": "tdec_2b"}})


def test_cli_round_trip_and_duplicate_keys():
    cmd = [sys.executable, "-B", "-m", "round6"]

    def call(args, data=None):
        return subprocess.run(
            [*cmd, *args], input=data, capture_output=True, text=True, timeout=20, check=False
        )

    a = call(["demo", "route", "--input"])
    b = call(["run", "--trace"], a.stdout)
    c = call(["check"], b.stdout)
    assert a.returncode == b.returncode == c.returncode == 0
    assert json.loads(c.stdout)["target_reads"] == 0
    bad = call(["plan"], '{"query":{"limit":1,"limit":2}}')
    assert bad.returncode == 2 and "duplicate JSON key" in bad.stderr


@pytest.mark.skipif(not (Path(ROOT) / "SHA256SUMS").exists(), reason="optional Main4 metadata")
def test_local_sensitivity_from_frozen_catalog_only():
    def report(w, **kw):
        return surface("biodex_reaction", width=w, tokens=2211, price=1, **kw)

    assert report(4)["stable_winners"] == ["tdec_0p8b"]
    assert report(32)["stable_winners"] == ["tdec_2b"]
    assert report(32, F=5)["stable_winners"] == ["keep"]
    assert report(4, low="tdec_0p8b", frozen=0.4, pi=0.4)["stable_winners"] == ["tdec_9b"]


def test_report_compares_requested_floor_to_frozen_path():
    doc = presets()["expectation"]
    x = query(doc, execute=True, trace=True)
    assert x["result"]["quality"]["utility"] == (0, 0)
    assert x["acceptance"] == {
        "quality_scope": "model",
        "compiled_execution_valid": True,
        "issuance_required": False,
        "issuance_status": "DISABLED",
        "requested_floor_on_frozen_path": "refuted",
    }
    assert verify_document(x)["acceptance"] == x["acceptance"]
    x["acceptance"]["requested_floor_on_frozen_path"] = "proved"
    with pytest.raises(ValueError, match="acceptance"):
        verify_document(x)
    doc["risk"]["quality_scope"] = "hard"
    assert not query(doc, execute=True)["target_reads"]
    m = query(presets()["mixed"], execute=True, trace=True)
    assert verify_document(m)["acceptance"]["requested_floor_on_frozen_path"] == "proved"


def test_invalid_primitive_inputs():
    for amendment in (
        {"guarantees": {"success": ["tdec_2b", "tdec_2b"]}},
        {"guarantees": {"max_charge_ratio": True}},
        {"controls": {"prior_weight": False}},
        {"controls": {"probe_tier": ""}},
        {"query": {"l_fp": True}},
        {"query": {"budgets": {"exec": True}}},
    ):
        with pytest.raises(ValueError):
            query(amendment)
