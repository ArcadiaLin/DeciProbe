"""Trace JSON must survive a cold read without the DM endpoint or optimizer."""

import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import inf, isnan, nan

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, SyntheticSurface, make_domain, response
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.optimizer.routes import Planner
from round6.runtime.session import Run, run
from round6.runtime.trace_io import dump, load_and_check
from system.v2.contract import Budgets, QueryContract


def case(job=None, *, answer=None, endpoint=Endpoint, ratio=1):
    job = job or Job(
        Requirements(QueryContract(budgets=Budgets(exec=2))),
        Controls(groups=(), widths=(1, 4), detail=True),
    )
    bundle, catalog, costs = make_domain(8)
    inputs = (job, bundle, catalog, costs)
    result = run(*inputs, endpoint(costs, answer or response(6), ratio=ratio))
    return inputs, result, dump(*inputs, result)


def checksum(doc):
    # Recompute the public checksum so tests exercise schema and semantic checks.
    other = {k: v for k, v in doc.items() if k != "sha256"}
    raw = json.dumps(
        other, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    doc["sha256"] = sha256(raw.encode("utf-8")).hexdigest()
    return doc


def roundtrip(inputs, result, doc):
    text = json.dumps(doc, allow_nan=False, ensure_ascii=False, sort_keys=True)
    for encoded in (doc, text, text.encode("utf-8"), json.loads(text)):
        restored = load_and_check(encoded, *inputs)
        assert type(restored) is Run and restored == result and restored is not result
        assert restored.to_dict(detail=True) == result.to_dict(detail=True)
    return restored


def test_terminal_last_wave_detached_and_no_callbacks(monkeypatch):
    inputs, result, doc = case()

    def forbidden(*args, **kwargs):
        raise AssertionError("may not access the planner or backend")

    monkeypatch.setattr(Planner, "propose", forbidden)
    monkeypatch.setattr(Endpoint, "execute", forbidden)
    restored = roundtrip(inputs, result, doc)
    assert restored.routes[0]["terminal"]
    assert restored.routes[0]["wave_lower_ns"] == 1_600_000_000
    assert restored.routes[0]["exec_room_ns"] == 2_000_000_000
    assert dump(*inputs, restored) == doc
    restored.waves[0]["receipts"][0]["error"] = "changed"
    assert doc["run"]["waves"]["$tuple"][0]["receipts"]["$tuple"][0]["error"] == ""
    assert result.waves[0]["receipts"][0]["error"] == ""
    for key, value in (("terminal", False), ("wave_lower_ns", 1), ("exec_room_ns", 1)):
        bad = deepcopy(doc)
        bad["run"]["routes"]["$tuple"][0][key] = value
        with pytest.raises(ValueError):
            load_and_check(checksum(bad), *inputs)


def test_tuples_in_groups_and_nested_diagnostics():
    class WithMetadata(Endpoint):
        def provenance(self):
            return (
                ("backend", "synthetic-metadata"),
                ("extra", {("all", TIERS[0], 4): [("one", 1)], "$extra": (2**80, -inf)}),
            )

    cfg = Controls(groups=("S2",), tiers=(TIERS[0],), widths=(1, 4, 8))
    j = Job(Requirements(QueryContract(), "logical", goal="cost"), cfg, Guarantees(TIERS))
    inputs, d, doc = case(j, endpoint=WithMetadata)
    restored = roundtrip(inputs, d, doc)
    assert restored.waves[0]["branch"] == ("one", "one")
    assert type(restored.waves[0]["verify"]) is tuple
    assert restored.routes[0]["exec_room_ns"] == inf
    assert doc["run"]["stats"]["query"]["contract"]["query"]["budgets"]["exec"] == {
        "$float": "+inf"
    }
    assert restored.stats["source"]["extra"]["$extra"] == (2**80, -inf)
    bad = deepcopy(doc)
    pairs = bad["run"]["stats"]["source"]["extra"]["$map"]
    pairs.append(deepcopy(pairs[0]))
    with pytest.raises(ValueError, match="duplicate"):
        load_and_check(checksum(bad), *inputs)


def test_paid_reference_gate_history_requires_completed_confirmation():
    cfg = Controls(groups=("S2",), tiers=(TIERS[-1],), widths=(1,), gate_weight=2.0)
    j = Job(
        Requirements(QueryContract(budgets=Budgets(exec=200)), "logical", goal="cost"),
        cfg,
        Guarantees(TIERS),
    )
    inputs, d, doc = case(j)
    restored = roundtrip(inputs, d, doc)
    assert restored.stats["history"]["n"] == 2
    assert restored.routes[1]["winner"]["facts"]["history"]["n"] == 1
    bad = deepcopy(doc)
    bad["run"]["stats"]["history"]["strata"][0]["events"][0]["hits"] = 0
    with pytest.raises(ValueError, match="gate"):
        load_and_check(checksum(bad), *inputs)
    inputs, d, doc = case(j, answer=lambda _: None)
    restored = roundtrip(inputs, d, doc)
    assert restored.status == "SUCCESS_BREACH" and restored.stats["history"]["n"] == 0


def test_prior_free_reference_and_frozen_audit():
    b, c, t = make_domain(8)
    c.notes["cold_start"] = True
    c.sources = ("cold_start",)
    c.selectivity_prior = None
    c.version = c.digest()
    job = Job(
        Requirements(QueryContract(epsilon_ref=0.0, limit=1), eligibility="reference"),
        Controls(tiers=TIERS[-1:], groups=(), completion_only=True),
        Guarantees(TIERS),
    )
    inputs = job, b, c, t
    d = run(*inputs, Endpoint(t, response(6)))
    restored = roundtrip(inputs, d, dump(*inputs, d))
    assert not restored.routes and restored.frozen.quality["paired"] == (0, 0)
    q = QueryContract(limit=2, budgets=Budgets(exec=6, audit=50))
    r = Requirements(q, audit_n=4, audit_seed=7, audit_delta=0.05)
    inputs, d, doc = case(Job(r, Controls(groups=())))
    restored = roundtrip(inputs, d, doc)
    assert restored.audit["status"] == "BOUND" and restored.waves[-1]["phase"] == "audit"
    doc["run"]["audit"]["missed_upper"] += 1
    with pytest.raises(ValueError, match="audit"):
        load_and_check(checksum(doc), *inputs)


def test_paid_anchor_map_and_bounded_failure_traces():
    q = QueryContract(budgets=Budgets(exec=50, tune=50))
    cfg = Controls(
        probe=4, probe_tier=TIERS[0], local_map=True, anchors=4, access="bm25", detail=True
    )
    inputs, d, doc = case(Job(Requirements(q), cfg))
    assert roundtrip(inputs, d, doc).stats["map"]

    def lost(_):
        raise RuntimeError("no receipt")

    for params, status in (
        ({"ratio": 0.75}, "TARIFF_MISMATCH"),
        ({"ratio": 1.2}, "PRICE_BREACH"),
        ({"answer": lost}, "SETTLEMENT_UNKNOWN"),
    ):
        inputs, d, doc = case(**params)
        restored = roundtrip(inputs, d, doc)
        assert not restored.valid and restored.status == status
        assert (restored.cost is None) == (status == "SETTLEMENT_UNKNOWN")


def test_malformed_paid_readout_uses_an_explicit_nonfinite_tag():
    class Fault(Endpoint):
        def execute(self, actions):
            rows = super().execute(actions)
            return (replace(rows[0], probabilities=(nan, 0.0)), *rows[1:])

    inputs, d, doc = case(endpoint=Fault)
    assert d.status == "INVALID_RECEIPT"
    text = json.dumps(doc, allow_nan=False)
    restored = load_and_check(text, *inputs)
    assert isnan(restored.waves[0]["receipts"][0]["probabilities"][0])
    assert restored.status == d.status and restored.cost == d.cost


def test_binding_includes_unexecuted_membership_order_and_tariff():
    inputs, d, doc = case()
    j, b, c, t = inputs
    assert d.stats["calls"] == 1
    action = replace(b.actions[-1], members=tuple(reversed(b.actions[-1].members)))
    changed = replace(b, actions=(*b.actions[:-1], action))

    class SameVersion(SyntheticSurface):
        @staticmethod
        def call_cost(tier, kind, tokens, wave_size=32):
            price = SyntheticSurface.call_cost(tier, kind, tokens, wave_size)
            return price * 2 if tier == TIERS[-1] and wave_size == 4 else price

    for alt in (
        (replace(j, controls=replace(j.controls, seed=1)), b, c, t),
        (j, changed, c, t),
        (j, replace(b, candidates=b.candidates[::-1]), c, t),
        (j, b, replace(c, version="foreign"), t),
        (j, b, c, replace(t, surface=SameVersion())),
        (j, b, c, replace(t, context_limit=1000)),
    ):
        with pytest.raises(ValueError, match="binding"):
            load_and_check(doc, *alt)
    with pytest.raises(ValueError, match="public"):
        load_and_check(doc, j, replace(b, observations=(object(),)), c, t)


def test_checksum_rebinding_does_not_bypass_schema_and_summary_checks():
    inputs, _, doc = case()
    original = deepcopy(doc)
    doc["run"]["status"] = "OTHER"
    with pytest.raises(ValueError, match="checksum"):
        load_and_check(doc, *inputs)
    for path in [
        (),
        ("run",),
        ("run", "stats"),
        ("run", "frozen"),
        ("inputs",),
        ("run", "waves", "$tuple", 0),
        ("run", "routes", "$tuple", 0),
        ("run", "routes", "$tuple", 0, "winner"),
        ("run", "waves", "$tuple", 0, "receipts", "$tuple", 0),
    ]:
        bad = deepcopy(original)
        obj = bad
        for key in path:
            obj = obj[key]
        obj["unknown"] = 123
        with pytest.raises(ValueError):
            load_and_check(checksum(bad), *inputs)
    for key, val in (("covered", False), ("valid", False), ("returned", []), ("waves", [])):
        bad = deepcopy(original)
        bad["run"][key] = val
        with pytest.raises(ValueError):
            load_and_check(checksum(bad), *inputs)


def test_reject_duplicate_json_keys_noncanonical_types_and_unsafe_values():
    inputs, _, doc = case()
    text = json.dumps(doc)
    duplicate = text.replace('"phase": "scan"', '"phase":"other","phase":"scan"', 1)
    assert duplicate != text and json.loads(duplicate) == doc
    for value in (
        duplicate,
        '{"schema":1,"schema":2}',
        '{"a":NaN}',
        '{"x":1e1000}',
        b"\xff",
        "/unused/path.json",
        "[]",
    ):
        with pytest.raises(ValueError):
            load_and_check(value, *inputs)

    class Trap:
        def __reduce__(self):
            raise AssertionError("deserialization hooks must remain unreachable")

    for invalid in (
        {"$class": "Trap"},
        {"$float": "inf"},
        {"$int": "0001"},
        {"$tuple": [], "extra": 1},
        {"$map": [[True, 1]]},
        {"$tuple": {}},
        (),
        Trap(),
        inf,
        nan,
        2**64,
    ):
        bad = deepcopy(doc)
        bad["run"]["stats"]["history"] = invalid
        with pytest.raises(ValueError):
            load_and_check(bad, *inputs)


if __name__ == "__main__":
    from round6.validation.test_check import stress

    def check_json(job, bundle, cat, costs, result):
        args = job, bundle, cat, costs
        doc = dump(*args, result)
        raw = json.dumps(doc, sort_keys=True, allow_nan=False).encode("utf-8")
        if load_and_check(raw, *args) != result:
            raise ValueError("JSON round trip changed the result")

    raise SystemExit(int(bool(stress(verify=check_json))))
