"""Synthetic conflict tests for Layer-3 closure rollback, strict-order cycles, and S4 circuit repair.

All fixtures are synthetic (no held-out data, no model calls). Engine-level tests drive
``RelationClosureEngine`` directly over a real ``ControllerState``; end-to-end tests go through
``system.runner.run`` so that ``ControlRuntime`` rollback, repair, and accounting are exercised.
"""

import itertools
from types import SimpleNamespace

import pytest

from eval import load_custom_bundle
from system.contracts import ActionSpec, Candidate, Decision, QueryContract
from system.layer3.closure import ClosureSpec, RelationClosureEngine
from system.layer3.controls import extract_control_report
from system.layer3.policies import StaticS0, StaticScore
from system.layer3.state import ControllerState
from system.runner import audit_trace, run

# ---------------------------------------------------------------------------
# Engine-level helpers
# ---------------------------------------------------------------------------


def key(cid):
    return f"s0:{cid}"


def engine_setup(kind, cids):
    candidates = {c: Candidate(c, prior=0.5) for c in cids}
    state = ControllerState(candidates, {"p": tuple(cids)})
    catalog = SimpleNamespace(
        actions={key(c): ActionSpec(key(c), "S0", "t", (c,), 1, 1.0) for c in cids}
    )
    spec = ClosureSpec(kind=kind, pair_map={c: (c[0], c[1]) for c in cids}, basis="synthetic")
    return RelationClosureEngine(spec), state, catalog


def observe(state, **probs):
    for cid, p in probs.items():
        state.update(Decision(cid, p, "S0", (key(cid),)))


def snapshot(state):
    return dict(state.decisions)


# ---------------------------------------------------------------------------
# Closure conflict rollback (equivalence)
# ---------------------------------------------------------------------------


def test_equivalence_conflict_rolls_back_only_coupled_inferences():
    eng, state, cat = engine_setup("equivalence", ["ab", "bc", "ac", "ca", "xy", "yz", "xz"])
    observe(state, ab=0.99, bc=0.99, xy=0.99, yz=0.99)
    assert eng.apply_wave(state, cat, 1) == ()
    for cid, deps in [("ac", ("ab", "bc")), ("ca", ("ab", "bc")), ("xz", ("xy", "yz"))]:
        d = state.decisions[cid]
        assert (d.source, d.probability) == ("closure:equivalence", 1.0)
        assert d.dependencies == tuple(sorted(key(c) for c in deps))
    assert eng.inferred_pos_count == 3

    # A paid direct negative observation inside the {a,b,c} cluster contradicts closure.
    observe(state, ac=0.01)
    rolled = eng.apply_wave(state, cat, 2)
    assert rolled == ("ca",)
    assert eng.halted and eng.rolled_back_count == 1
    (conflict,) = eng.conflicts
    assert conflict.reason == "equivalence intra-cluster negative edge conflict"
    assert conflict.trigger_key == key("ac")
    assert conflict.support_keys == tuple(sorted(key(c) for c in ("ab", "bc", "ac")))
    assert conflict.rolled_back == ("ca",)

    ca = state.decisions["ca"]
    assert (ca.source, ca.probability, ca.dependencies) == ("prior", 0.5, ())
    assert key("ac") in ca.triggered_by and key("ab") in ca.triggered_by
    # Dependency graph must no longer link the rolled-back candidate to its old support.
    assert "ca" not in state.affected(key("ab"))
    # Uncoupled inference survives; direct observations are never rolled back.
    assert state.decisions["xz"].source == "closure:equivalence"
    for cid in ("ab", "bc", "ac", "xy", "yz"):
        assert state.decisions[cid].source == "S0"


def test_halted_engine_ignores_later_edges_and_rollback_all_clears_survivors():
    eng, state, cat = engine_setup("equivalence", ["ab", "bc", "ca", "xy", "yz", "xz", "zw", "xw"])
    observe(state, ab=0.99, bc=0.99, xy=0.99, yz=0.99)
    eng.apply_wave(state, cat, 1)
    observe(state, ca=0.01)
    assert eng.apply_wave(state, cat, 2) == ()  # conflict, but no closure decision was coupled
    assert eng.halted and eng.conflicts[0].rolled_back == ()

    before = snapshot(state)
    counts = (eng.pos_edges_count, eng.inferred_pos_count, len(eng.processed_s0_keys))
    observe(state, zw=0.99)
    assert eng.apply_wave(state, cat, 3) == ()
    assert state.decisions["xw"] == before["xw"]  # no new inference after halt
    assert (eng.pos_edges_count, eng.inferred_pos_count, len(eng.processed_s0_keys)) == counts

    rolled = eng.rollback_all_unverified(state, trigger_keys=("audit:k",))
    assert rolled == ("xz",)
    xz = state.decisions["xz"]
    assert xz.source == "prior" and "audit:k" in xz.triggered_by
    assert not any(d.source.startswith("closure:") for d in state.decisions.values())


def test_same_wave_bridge_conflict_with_only_direct_edges_rolls_back_nothing():
    eng, state, cat = engine_setup("equivalence", ["ab", "ac", "bc"])
    observe(state, ab=0.99, ac=0.01, bc=0.99)
    assert eng.apply_wave(state, cat, 1) == ()
    assert eng.halted
    (conflict,) = eng.conflicts
    assert conflict.reason == "equivalence positive/negative bridge conflict"
    assert conflict.trigger_key == key("bc")
    assert set(conflict.support_keys) == {key("ab"), key("ac"), key("bc")}
    assert all(d.source == "S0" for d in state.decisions.values())


def test_end_to_end_closure_conflict_repairs_rolled_back_inference():
    rows = {"ab": 0.99, "bc": 0.99, "ac": 0.99, "cd": 0.99, "ad": 0.01}
    b, y = point_bundle(rows)
    controls = {
        "closure": {
            "kind": "equivalence",
            "pair_map": {i: tuple(i) for i in y.labels},
            "basis": "synthetic",
        }
    }
    out = run(QueryContract(wave_size=2), StaticS0("t"), b, controls=controls)
    audit_trace(out, b)
    rep = extract_control_report(out)["closure"]
    assert rep["halted"] and rep["inferred_pos"] == 1 and rep["rolled_back"] == 1
    (conflict,) = rep["conflicts"]
    assert conflict["reason"] == "equivalence positive/negative bridge conflict"
    assert conflict["rolled_back"] == ["ac"]
    assert rep["repaired"] == 1 and rep["repair_cost"] == 1.0
    dec = {d.candidate_id: d for d in out.decisions}
    assert dec["ac"].source == "S0" and dec["ac"].dependencies == ('["t","S0",0,"ac"]',)
    assert '["t","S0",0,"cd"]' in dec["ac"].triggered_by
    # Full coverage: the rollback spends the saved call back; no candidate is left at prior.
    assert out.cost == 5 and all(d.source == "S0" for d in out.decisions)
    assert set(out.returned) == {"ab", "bc", "ac", "cd"}


def test_conflict_without_recompute_leaves_rolled_back_candidate_unpaid():
    rows = {"ab": 0.99, "bc": 0.99, "ac": 0.99, "cd": 0.99, "ad": 0.01}
    b, y = point_bundle(rows)
    controls = {
        "closure": {
            "kind": "equivalence",
            "pair_map": {i: tuple(i) for i in y.labels},
            "basis": "synthetic",
            "recompute_on_conflict": False,
        }
    }
    out = run(QueryContract(wave_size=2), StaticS0("t"), b, controls=controls)
    audit_trace(out, b)
    rep = extract_control_report(out)["closure"]
    assert rep["rolled_back"] == 1 and rep["repaired"] == 0
    dec = {d.candidate_id: d for d in out.decisions}
    # Once closure halts, the static S0 policy itself re-covers the rolled-back candidate.
    assert dec["ac"].source == "S0" and out.cost == 5


# ---------------------------------------------------------------------------
# Strict partial-order cycles and contradictions
# ---------------------------------------------------------------------------


def test_strict_order_three_cycle_rolls_back_inferred_order():
    eng, state, cat = engine_setup("strict_order", ["ab", "bc", "ac", "ca"])
    observe(state, ab=0.99, bc=0.99)
    eng.apply_wave(state, cat, 1)
    assert (state.decisions["ac"].probability, state.decisions["ca"].probability) == (1.0, 0.0)
    assert eng.inferred_pos_count == 1 and eng.inferred_neg_count == 1

    observe(state, ca=0.99)  # c < a closes the cycle a < b < c < a
    assert eng.apply_wave(state, cat, 2) == ("ac",)
    (conflict,) = eng.conflicts
    assert conflict.reason == "strict_order cycle detected"
    assert conflict.support_keys == tuple(sorted(key(c) for c in ("ab", "bc", "ca")))
    assert state.decisions["ac"].source == "prior"
    assert key("ca") in state.decisions["ac"].triggered_by


@pytest.mark.parametrize(
    ("cids", "probs", "reason", "trigger"),
    [
        (["ab", "ba"], {"ab": 0.99, "ba": 0.99}, "strict_order cycle detected", "ba"),
        (["aa", "ab"], {"aa": 0.99}, "strict_order irreflexivity conflict", "aa"),
    ],
)
def test_strict_order_two_cycle_and_self_loop(cids, probs, reason, trigger):
    eng, state, cat = engine_setup("strict_order", cids)
    observe(state, **probs)
    assert eng.apply_wave(state, cat, 1) == ()
    assert eng.halted and eng.conflicts[0].reason == reason
    assert eng.conflicts[0].trigger_key == key(trigger)


def test_strict_order_negative_contradicts_positive_chain():
    eng, state, cat = engine_setup("strict_order", ["ab", "bc", "ac", "ca"])
    observe(state, ab=0.99, bc=0.99)
    eng.apply_wave(state, cat, 1)
    observe(state, ac=0.01)
    assert eng.apply_wave(state, cat, 2) == ("ca",)
    assert eng.conflicts[0].reason == "strict_order negative contradicts positive chain"
    assert state.decisions["ca"].source == "prior"


def test_strict_order_positive_chain_contradicts_earlier_direct_negative():
    eng, state, cat = engine_setup("strict_order", ["ab", "bc", "ac", "cb"])
    observe(state, ac=0.01)
    eng.apply_wave(state, cat, 1)
    observe(state, ab=0.99, bc=0.99)
    assert eng.apply_wave(state, cat, 2) == ()
    (conflict,) = eng.conflicts
    assert conflict.reason == "strict_order contradicts direct negative S0"
    assert set(conflict.support_keys) == {key("ab"), key("bc"), key("ac")}
    # ab was ingested before the conflict on bc; no closure decision may survive the halt.
    assert state.decisions["cb"].source == "prior"


def test_end_to_end_cycle_halts_closure_without_losing_coverage():
    b, y = point_bundle({"ab": 0.99, "bc": 0.99, "ca": 0.99, "ac": 0.99})
    controls = {
        "closure": {
            "kind": "strict_order",
            "pair_map": {i: tuple(i) for i in y.labels},
            "basis": "synthetic",
        }
    }
    out = run(QueryContract(wave_size=3), StaticS0("t"), b, controls=controls)
    audit_trace(out, b)
    rep = extract_control_report(out)["closure"]
    assert rep["halted"] and rep["conflicts"][0]["reason"] == "strict_order cycle detected"
    assert rep["inferred_pos"] == rep["inferred_neg"] == 0
    assert out.cost == 4 and all(d.source == "S0" for d in out.decisions)
    # Observed limitation: the three contradictory direct edges are all still returned.
    assert {"ab", "bc", "ca"} <= set(out.returned)


# ---------------------------------------------------------------------------
# S4 spot-audit circuit break and repair
# ---------------------------------------------------------------------------

ENTITIES = "abcde"
S4_PAIRS = ["".join(p) for p in itertools.combinations(ENTITIES, 2)]


def point_bundle(probs):
    rows = [{"candidate_id": i, "label": int(p > 0.5)} for i, p in probs.items()]
    acts = [
        {"candidate_id": i, "tier": "t", "prob_true": p, "prompt_tokens": 1}
        for i, p in probs.items()
    ]
    return load_custom_bundle(rows, acts, rates={"t": 1e6})


def s4_bundle(s0_prob):
    """Score view orders a > b > c > d > e (S4 says every pair is true); S0 returns s0_prob."""
    rows = [
        {"candidate_id": c, "label": int(s0_prob > 0.5), "entity_keys": list(c)} for c in S4_PAIRS
    ]
    acts = [
        {"candidate_id": c, "tier": "t", "prob_true": s0_prob, "prompt_tokens": 1} for c in S4_PAIRS
    ]
    ents = [
        {
            "tier": "t",
            "entity_key": e,
            "probs": [int(k == 4 - n) for k in range(5)],
            "prompt_tokens": 1,
        }
        for n, e in enumerate(ENTITIES)
    ]
    return load_custom_bundle(rows, acts, entities_df=ents, rates={"t": 1e6})


def s4_run(s0_prob, scope="mechanism", budget=None, **audit):
    b, _ = s4_bundle(s0_prob)
    controls = {
        "admissions": [{"target": "S4", "mode": "declared", "basis": "synthetic"}],
        "spot_audit": {"mechanisms": ["S4"], "sample_size": 1, "repair_scope": scope, **audit},
    }
    q = (
        QueryContract(wave_size=10)
        if budget is None
        else QueryContract(wave_size=10, budget=budget)
    )
    out = run(q, StaticScore("t"), b, controls=controls)
    audit_trace(out, b)
    rep = extract_control_report(out)
    return out, rep["spot_audit"]["S4"], rep["admissions"]["S4"]


def test_s4_audit_agreement_keeps_mechanism_admitted():
    out, stats, adm = s4_run(0.99)
    assert not stats["tripped"] and stats["audited"] == 1 and stats["mismatches"] == 0
    assert adm["admitted"] and stats["rolled_back"] == stats["repair_calls"] == 0
    assert out.cost == 6  # 5 entity atoms + 1 audit
    assert sum(d.source == "S4" for d in out.decisions) == 9


def test_s4_circuit_break_rolls_back_and_repairs_whole_mechanism():
    out, stats, adm = s4_run(0.01)
    (audited,) = stats["sampled_cids"]
    assert stats["tripped"] and stats["trip_wave"] == 1 and stats["mismatch_rate"] == 1.0
    assert adm["status"] == "denied" and adm["reason"] == "spot-audit circuit break"
    assert stats["affected"] == stats["rolled_back"] == stats["repaired"] == 9
    assert stats["repair_cost"] == 9.0 and stats["unrepaired"] == 0
    assert out.cost == 5 + 1 + 9
    for d in out.decisions:
        assert d.source == "S0" and d.probability == 0.01
        if d.candidate_id != audited:
            # Repaired decisions are triggered by the withdrawn S4 atom observations.
            assert set(d.triggered_by) == {
                f'["t","S0",0,"{audited}"]',
                *(f'["t","S4",0,"{e}"]' for e in d.candidate_id),
            }
    assert out.returned == ()


def test_s4_repair_provenance_keeps_audit_trigger():
    out, stats, _ = s4_run(0.01)
    (audited,) = stats["sampled_cids"]
    audit_key = f'["t","S0",0,"{audited}"]'
    assert all(audit_key in d.triggered_by for d in out.decisions if d.candidate_id != audited)


def test_s4_affected_scope_repairs_only_coupled_but_fallback_recovers_rest():
    out, stats, _ = s4_run(0.01, scope="affected")
    (audited,) = stats["sampled_cids"]
    coupled = {c for c in S4_PAIRS if c != audited and set(c) & set(audited)}
    assert stats["affected"] == stats["rolled_back"] == stats["repair_calls"] == len(coupled)
    dec = {d.candidate_id: d for d in out.decisions}
    for cid in S4_PAIRS:
        if cid in coupled:
            assert dec[cid].triggered_by, cid
        elif cid != audited:
            assert not dec[cid].triggered_by, cid
    # Observed: uncoupled S4 decisions are re-paid by the static S0 fallback after the
    # mechanism is denied, so the narrower repair scope saves no cost here.
    assert "fallback S0" in [t.reason for t in out.traces]
    assert out.cost == 15 and all(d.source == "S0" for d in out.decisions)


def test_s4_repair_under_budget_prioritises_coupled_and_counts_unrepaired():
    out, stats, _ = s4_run(0.01, budget=9)
    (audited,) = stats["sampled_cids"]
    coupled = {c for c in S4_PAIRS if c != audited and set(c) & set(audited)}
    assert out.cost <= 9 and out.stop_reason == "budget exhausted"
    assert stats["rolled_back"] == 9 and stats["repaired"] == 3 and stats["unrepaired"] == 6
    dec = {d.candidate_id: d for d in out.decisions}
    repaired = {c for c, d in dec.items() if d.source == "S0" and c != audited}
    assert len(repaired) == 3 and repaired <= coupled
    left = {c for c, d in dec.items() if d.source == "prior"}
    assert len(left) == 6 and all(dec[c].probability is None for c in left)
    # Unrepaired rollbacks still carry the audit trigger on their prior decision.
    audit_key = f'["t","S0",0,"{audited}"]'
    assert all(audit_key in dec[c].triggered_by for c in left)
    assert not any(d.source == "S4" for d in out.decisions)


def test_s4_unrepaired_rollbacks_are_reported_as_unverified():
    out, _, _ = s4_run(0.01, budget=9)
    left = {d.candidate_id for d in out.decisions if d.source == "prior"}
    assert left and left <= {cid for cid, _ in out.unverified_reasons}
