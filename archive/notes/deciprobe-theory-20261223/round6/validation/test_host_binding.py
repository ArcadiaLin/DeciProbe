"""Native host traces bind the declared provider without giving target data to planning."""

import json
from copy import deepcopy

import pytest

from round6 import host
from round6.adapters.synthetic import TIERS, Endpoint, SyntheticView
from round6.contracts.config import wire
from round6.examples import presets


def _saved(request, *, detail=False):
    result = host.query(request, execute=True, trace=True, detail=detail)
    return json.loads(json.dumps(wire(result), sort_keys=True, allow_nan=False))


def _forbidden(*args, **kwargs):
    pytest.fail("verification must not execute or purchase target data")


def test_paid_source_is_bound_before_projection_and_never_read_on_check(monkeypatch):
    request = presets()["paid"]
    doc = _saved(request, detail=True)
    assert doc["result"]["spent_ns"]["part"] == 2_000_000_000
    monkeypatch.setattr(Endpoint, "execute", _forbidden)
    monkeypatch.setattr(SyntheticView, "purchase", _forbidden)
    assert host.verify_document(doc)["target_reads"] == 0
    monkeypatch.setattr(host, "inputs", _forbidden)
    for key, value in (
        ("seed", 42),
        ("drift", True),
        ("reverse", True),
        ("ratio", 0.5),
        ("view_cost", 999),
    ):
        changed = deepcopy(doc)
        changed["source"][key] = value
        with pytest.raises(ValueError, match="binding"):
            host.verify_document(changed)


def test_provider_and_actual_view_bill_have_independent_semantic_checks(monkeypatch):
    doc = _saved(presets()["paid"])
    monkeypatch.setattr(Endpoint, "execute", _forbidden)
    monkeypatch.setattr(SyntheticView, "purchase", _forbidden)
    for field, value, reason in (
        ("ratio", 0.5, "provenance"),
        ("view_cost", 999, "materialization"),
        ("view_cost", None, "materialization"),
    ):
        changed = deepcopy(doc)
        if value is None:
            del changed["source"][field]
        else:
            changed["source"][field] = value
        # Exercise the semantic checks separately from the copy checksum.
        changed["host_sha256"] = host._host_digest(changed)
        with pytest.raises(ValueError, match=reason):
            host.verify_document(changed)


def test_reject_unknown_and_type_confused_report_fields():
    doc = _saved({"source": {"n": 1, "groups": False}, "query": {"budgets": {"exec": 2}}})
    assert doc["target_reads"] == 1 and host.verify_document(doc)["valid"]
    for key in ("proof", "risk_request", "portfolio", "unrestricted", "extra"):
        with pytest.raises(ValueError):
            host.verify_document(doc | {key: {}})
    for key in doc:
        with pytest.raises(ValueError):
            host.verify_document({k: v for k, v in doc.items() if k != key})
    for key in ("candidates", "target_reads"):
        with pytest.raises(ValueError):
            host.verify_document(doc | {key: True})
    for outer, inner in (("result", "valid"), ("acceptance", "compiled_execution_valid")):
        changed = deepcopy(doc)
        assert changed[outer][inner] is True
        changed[outer][inner] = 1
        with pytest.raises(ValueError, match="summary"):
            host.verify_document(changed)
    doc["job"]["unexpected"] = "anything"
    doc["host_sha256"] = host._host_digest(doc)
    with pytest.raises(ValueError, match="original query"):
        host.verify_document(doc)


def test_target_settings_do_not_change_the_public_proposal_or_alias_report():
    request = presets()["route"]
    alt = request | {"source": request["source"] | {"ratio": 0.5, "seed": 42, "reverse": True}}
    assert host.query(request)["proposal"] == host.query(alt)["proposal"]
    saved = host.query(alt, execute=True, trace=True)
    assert saved["status"] == "TARIFF_MISMATCH"
    alt["source"]["ratio"] = 1.0
    assert saved["source"]["ratio"] == 0.5
    assert not host.verify_document(saved)["valid"]


def test_reference_proof_keeps_its_original_scope():
    doc = _saved(presets()["common"] | {"unrestricted": True})
    assert doc["unrestricted"] is True
    assert host.verify_document(doc)["selection_verified"]
    with pytest.raises(ValueError):
        host.verify_document(doc | {"unrestricted": False})
    doc["proof"]["compiled"]["controls"]["completion_only"] = 1
    with pytest.raises(ValueError, match="reference request"):
        host.verify_document(doc)


def test_model_menu_rebuilds_selected_execution_and_checks_wire_types():
    doc = _saved(presets()["expectation"])
    assert doc["job"]["contract"]["query"]["utility_floor"] == 0.5
    assert doc["portfolio"]["selected_program"]["contract"]["query"]["utility_floor"] is None
    assert host.verify_document(doc)["selection_verified"]
    wrong = deepcopy(doc)
    wrong["portfolio"]["search_complete"] = 1
    with pytest.raises(ValueError, match="model selection"):
        host.verify_document(wrong)
    doc["portfolio"]["simulation_cpu_ns"] = -1
    with pytest.raises(ValueError):
        host.verify_document(doc)


def test_menu_rebuilds_strengthened_reference_coverage():
    doc = _saved(
        {
            "source": {"n": 2, "groups": False},
            "query": {"budgets": {"exec": 16}},
            "guarantees": {"success": [TIERS[-1]]},
            "risk": {
                "plans": ["reference_full"],
                "scenarios": [{"seed": 1}],
                "include_frozen": False,
            },
        }
    )
    original = doc["job"]["contract"]
    compiled = doc["portfolio"]["selected_program"]["contract"]
    assert original["coverage"] == "best" and compiled["coverage"] == "reference"
    assert compiled["eligibility"] == "reference" and compiled["query"]["epsilon_ref"] == 0
    assert host.verify_document(doc)["selection_verified"]
    compiled["coverage"] = "best"
    with pytest.raises(ValueError, match="model selection"):
        host.verify_document(doc)
