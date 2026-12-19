"""Engine-level regression scenarios (system-execution-workflow §6 and extra V2 checks)."""

from dataclasses import replace
from math import inf

import numpy as np
import pytest

from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.layer2.backends.replay import ReplayBackend
from system.v2.audit import audit_result
from system.v2.config import Mechanisms, Params, static_pointwise
from system.v2.contract import Budgets
from system.v2.controller import Engine, Proposal
from system.v2.costs import CostModel
from system.v2.data import FeatureVault
from system.v2.extensions import distinct_entity_actions, materialization_cost, pair_score
from system.v2.layer2 import Request
from system.v2.optimizer import OptimizerPolicy
from system.v2.policies import BandCascadePolicy, FixedTierPolicy
from system.v2.utility import g, platt
from system.v2.valuation import upgrade_unit_points

from .v2_synth import LO, MID, REF, akey, contract, make_bundle, make_catalog, struct_stats


def run(bundle, catalog, q, *, policy=None, mech=None, params=None, vault=None, specs=None):
    eng = Engine(
        q, catalog, bundle, ReplayBackend(bundle), policy=policy or OptimizerPolicy(), mechanisms=mech,
        params=params, cost_model=CostModel(mode="static"), vault=vault, bucket_specs=specs or {},
    )
    return eng, eng.run()


class Scripted:
    """Test policy: wave i dispatches script[i] (list of (action_key, purpose, extra, fresh))."""

    name = "scripted"

    def __init__(self, script, w=64):
        self.script, self.i, self.w = list(script), 0, w

    def propose(self, E, rec):
        if self.i >= len(self.script):
            return Proposal([], 0, "script_done", {})
        reqs = []
        for key, purpose, extra, fresh in self.script[self.i]:
            a = E.actions[key]
            if fresh is None:
                fresh = E.fresh_positions(a, a.tier) if a.kind in ("S1", "S2") else ()
            reqs.append(Request(a, purpose, extra=extra, fresh=tuple(fresh), predicted=a.cost))
        self.i += 1
        return Proposal(reqs, self.w, None, {"scripted": self.i})


def s0(t, c):
    return akey(t, "S0", 0, c)


# ---------------------------------------------------------------- §6 row 1: static equivalence
def test_all_optional_off_reproduces_frozen_pointwise():
    b, _ = make_bundle(60, seed=3)
    cat = make_catalog(platt={LO: (1.3, -0.2), MID: (1.0, 0.0), REF: (1.0, 0.0)})
    q = contract()
    m, p = static_pointwise(LO)
    _, opt = run(b, cat, q, mech=m, params=p)
    _, base = run(b, cat, q, policy=FixedTierPolicy(LO, order="random", w=32), mech=m, params=p)
    obs = {o.key: o for o in b.observations}
    expect = []
    for c in b.candidates:
        qv = obs[s0(LO, c.candidate_id)].probabilities[1]
        gv = g(platt(qv, 1.3, -0.2), q.A, q.F)
        if gv >= 0:
            expect.append((-gv, c.candidate_id))
    expect = tuple(c for _, c in sorted(expect))
    assert opt.returned == expect == base.returned
    assert all(d["best"] == LO for d in opt.decisions.values())
    assert opt.ledger["exec"]["settled"] == pytest.approx(base.ledger["exec"]["settled"])
    for r in (opt, base):
        rep = audit_result(r.to_json(), b)
        assert rep.ok, rep.failures


# ---------------------------------------------------------------- §6 row 2: masking
def test_undispatched_scores_do_not_affect_choices():
    b, _ = make_bundle(80, seed=5)
    cat = make_catalog()
    q = contract(exec=25.0)
    eng, r1 = run(b, cat, q)
    paid = eng.dispatched
    rng = np.random.default_rng(0)
    obs2 = []
    for o in b.observations:
        if o.key in paid or not o.probabilities:
            obs2.append(o)
        else:
            v = float(rng.uniform(0.01, 0.99))
            obs2.append(replace(o, probabilities=(1 - v, v)))
    b2 = replace(b, observations=tuple(obs2))
    _, r2 = run(b2, cat, q)
    assert r1.digest() == r2.digest()


# ---------------------------------------------------------------- groups enabled, never dispatched
@pytest.mark.parametrize("budget", [inf, 30.0])
def test_groups_without_dispatch_do_not_change_schedule(budget):
    groups = [("S1", LO, tuple(f"c{i:03d}" for i in range(j, j + 4)), (0.8, 0.2)) for j in range(0, 40, 4)]
    b, _ = make_bundle(60, seed=7, groups=groups)
    cat = make_catalog(structures={("S1", LO, 4): struct_stats("S1", LO, 4)})
    q = contract(exec=budget)
    base_m = Mechanisms(groups=(), probe_alpha=0.0)
    grp_m = Mechanisms(groups=(("S1", 4),), probe_alpha=0.0)
    p_no = Params(valuation=replace(Params().valuation, rho_max=0.0))  # prescreen rejects all groups
    _, r0 = run(b, cat, q, mech=base_m, params=p_no)
    _, r1 = run(b, cat, q, mech=grp_m, params=p_no)
    seq = lambda r: [[x["key"] for x in w.get("requests", [])] for w in r.waves]
    assert seq(r0) == seq(r1) and r0.returned == r1.returned
    assert not any(x["kind"] == "S1" for w in r1.waves for x in w.get("requests", []))


# ---------------------------------------------------------------- §6 row 3: probe then exit
def test_probe_fee_kept_and_same_tier_s0_not_recharged():
    members = tuple(f"c{i:03d}" for i in range(4))
    b, _ = make_bundle(10, seed=1, groups=[("S1", LO, members, (0.9, 0.1))])
    cat = make_catalog(structures={("S1", LO, 4): struct_stats("S1", LO, 4)})
    gk = akey(LO, "S1", 4, "g" + "-".join(members) + "S1")
    script = [
        [(gk, "probe_group", True, tuple(range(4)))] + [(s0(LO, c), "probe_pair", True, ()) for c in members],
        [(s0(LO, c), "scan", False, ()) for c in members] + [(s0(LO, "c005"), "scan", False, ())],
    ]
    _eng, r = run(b, cat, contract(exec=100.0), policy=Scripted(script), mech=Mechanisms(probe_alpha=0.5))
    assert r.by_purpose["probe_group"] > 0 and r.by_purpose["probe_pair"] > 0
    keys = [x["key"] for w in r.waves for x in w.get("requests", [])]
    assert len(keys) == len(set(keys))
    assert sum(1 for k in keys if k == s0(LO, members[0])) == 1
    so = next(iter(r.stats["structs"].values()))
    assert so["paired_n"] == 1
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- §6 row 4: paired difference
def test_paired_difference_zero_and_absolute_floor():
    b, truth = make_bundle(30, seed=2)
    cat = make_catalog()
    q = contract(epsilon_ref=0.0, limit=5)
    m, p = static_pointwise(REF)
    _eng, r = run(b, cat, q, mech=m, params=p, policy=FixedTierPolicy(REF, w=64, stop_when_full=False))
    assert r.predicted["paired_vs_reference"] == pytest.approx(0.0, abs=1e-9)
    assert r.predicted["floor_met"] is True
    M = sum(truth.values())
    assert r.predicted["utility"] == pytest.approx(q.r_tp * min(5, M))
    q2 = contract(utility_floor=1e6, limit=5)
    _, r2 = run(b, cat, q2, mech=m, params=p, policy=FixedTierPolicy(REF, w=64, stop_when_full=False))
    assert r2.predicted["floor_met"] is False


# ---------------------------------------------------------------- §6 row 5: S0 first, group closes later
def test_pointwise_positive_survives_group_close_and_skips_useless_s1():
    members = ("c000", "c001", "c002", "c003")
    qo = {(LO, "c000"): 0.95}
    b, _ = make_bundle(8, seed=4, groups=[("S1", LO, members, (0.95, 0.05))], q_override=qo)
    cat = make_catalog(structures={("S1", LO, 4): struct_stats("S1", LO, 4)})
    gk = akey(LO, "S1", 4, "g" + "-".join(members) + "S1")
    eng, r = run(b, cat, contract(), policy=Scripted([[(s0(LO, "c000"), "scan", False, ())], [(gk, "group", False, None)]]))
    assert r.decisions["c000"]["status"] == "judged" and "c000" in r.returned
    for c in members[1:]:
        assert r.decisions[c]["status"] == "closed" and c not in r.returned
    assert eng.group_known_positive(eng.actions[gk], LO)
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- §6 row 6/7: S2 balance & witness
def _s2_bundle(witness_q=0.1, witness_tokens=1000):
    members = ("c000", "c001", "c002", "c003")
    b, _ = make_bundle(6, seed=9, groups=[("S2", LO, members, (0.02, 0.01, 0.95, 0.01, 0.005, 0.005))], q_override={(LO, "c001"): witness_q})
    if witness_tokens != 1000:
        acts = tuple(replace(a, tokens=witness_tokens, cost=witness_tokens / 1000) if a.key == s0(LO, "c001") else a for a in b.actions)
        b = replace(b, actions=acts)
    gk = akey(LO, "S2", 4, "g" + "-".join(members) + "S2")
    return b, gk


def test_s2_skipped_when_balance_only_covers_the_group():
    b, gk = _s2_bundle()
    g_cost = next(a.cost for a in b.actions if a.key == gk)
    cat = make_catalog()
    nog = Params(tail_guard=False)
    _eng, r = run(b, cat, contract(exec=g_cost + 0.5), policy=Scripted([[(gk, "group", False, None)]]), params=nog)
    assert not r.waves[0].get("requests") and any(k == gk for k, _ in r.waves[0]["rejected"])
    _eng, r = run(b, cat, contract(exec=g_cost + 1.0 + 1e-9), policy=Scripted([[(gk, "group", False, None)]] + [[]] * 2), params=nog)
    assert r.waves[0]["requests"][0]["key"] == gk


def test_costlier_witness_unaffordable_stays_unjudged():
    b, gk = _s2_bundle(witness_tokens=5000)
    g_cost = next(a.cost for a in b.actions if a.key == gk)
    _eng, r = run(b, make_catalog(), contract(exec=g_cost + 1.0 + 1e-9), policy=Scripted([[(gk, "group", False, None)], []]), params=Params(tail_guard=False))
    assert r.decisions["c001"]["status"] == "unjudged" and "c001" not in r.returned
    assert any(u["cid"] == "c001" and u["reason"] == "witness_unaffordable" for u in r.unfulfilled)
    assert audit_result(r.to_json(), b).ok


def test_witness_failing_s0_is_not_returned():
    b, gk = _s2_bundle(witness_q=0.05)
    _eng, r = run(b, make_catalog(), contract(exec=100.0), policy=Scripted([[(gk, "group", False, None)], []]))
    verifies = [x for w in r.waves for x in w.get("requests", []) if x["purpose"] == "verify"]
    assert [x["members"] for x in verifies] == [["c001"]]  # cross-wave verification from the commitment
    assert r.decisions["c001"]["status"] == "judged" and "c001" not in r.returned
    for c in ("c000", "c002", "c003"):
        assert r.decisions[c]["status"] == "closed"
    led = r.waves[0]["ledger"]["exec"]
    assert led["committed"] > 0  # follow-up locked across the wave boundary
    assert r.ledger["exec"]["committed"] == 0
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- §6 row 8: S4 partial pairs
def test_entity_score_materialization_is_distinct_sum():
    cands = [Candidate(f"p{i}", None, (), "", (f"e{i}", f"e{i + 1}")) for i in range(4)]
    acts, obs = [], []
    for c in cands:
        k = akey(LO, "S0", 0, c.candidate_id)
        acts.append(ActionSpec(k, "S0", LO, (c.candidate_id,), 500, 0.5, fingerprint=k))
        obs.append(Observation(k, (0.5, 0.5)))
    score = {}
    for e in range(5):
        k = akey(LO, "S4", 0, f"e{e}")
        aff = tuple(c.candidate_id for c in cands if f"e{e}" in c.entities)
        a = ActionSpec(k, "S4", LO, aff, 300, 0.3 + 0.01 * e, entity_key=f"e{e}", fingerprint=k)
        acts.append(a)
        obs.append(Observation(k, (0.1, 0.2, 0.4, 0.2, 0.1)))
        score[LO, f"e{e}"] = a
    b = ReplayBundle(tuple(cands), tuple(acts), tuple(obs))
    need = distinct_entity_actions([("e0", "e1"), ("e1", "e2")], LO, score, set())
    assert [a.entity_key for a in need] == ["e0", "e1", "e2"]
    eng, r = run(b, make_catalog(), contract(), policy=Scripted([[(a.key, "score", False, ()) for a in need]]))
    assert r.ledger["exec"]["settled"] == pytest.approx(materialization_cost(need, lambda a: a.cost))
    assert set(eng.entity_scores) == {(LO, "e0"), (LO, "e1"), (LO, "e2")}
    assert pair_score([0, 0, 1, 0, 0], [0, 1, 0, 0, 0]) == pytest.approx(1.0)
    assert pair_score([0.2] * 5, [0.2] * 5) == pytest.approx(0.4)


# ---------------------------------------------------------------- §6 row 9: infeasible budget
def test_insufficient_budget_records_unjudged_and_stop():
    b, _ = make_bundle(20, seed=8)
    _, r = run(b, make_catalog(), contract(exec=0.1, utility_floor=5.0))
    assert r.stop_reason
    assert all(d["status"] == "unjudged" for d in r.decisions.values())
    assert r.ledger["exec"]["settled"] == 0
    assert r.predicted["floor_met"] is False
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- multi-budget & calibration
def test_tuning_budget_is_separate_and_capped():
    b, _ = make_bundle(80, seed=11)
    cat = make_catalog()
    q = contract(budgets=Budgets(exec=40.0, tune=20.0))
    _eng, r = run(b, cat, q, mech=Mechanisms(groups=()))
    assert r.ledger["tune"]["settled"] <= 20.0 + 1e-9 and r.ledger["exec"]["settled"] <= 40.0 + 1e-6
    anchors = [x for w in r.waves for x in w.get("requests", []) if x["purpose"] == "anchor"]
    assert anchors and all(x["account"] == "tune" and x["tier"] == REF for x in anchors)
    assert r.stats["map_fits"]
    assert audit_result(r.to_json(), b).ok
    _, r0 = run(b, cat, contract(budgets=Budgets(exec=40.0, tune=0.0)), mech=Mechanisms(groups=()))
    assert r0.ledger["tune"]["settled"] == 0 and "anchor" not in r0.by_purpose
    assert all(fit["n_tune"] == 0 for fit in r0.stats["map_fits"].values())


# ---------------------------------------------------------------- feature isolation (paid view)
def test_paid_feature_hidden_until_paid():
    b, _ = make_bundle(64, seed=12)
    assert all("bge_m3_cos" not in dict(c.features) for c in b.candidates)
    vals = {c.candidate_id: float(i) / 64 for i, c in enumerate(b.candidates)}
    vault = FeatureVault({"bge_m3_cos": 2.0}, {"bge_m3_cos": vals})
    specs = {"bge": {"feature": "bge_m3_cos", "zero": False, "edges": [0.25, 0.5, 0.75]}}
    mech = Mechanisms(schemes=("single",), paid_view="bge", groups=())
    eng, r = run(b, make_catalog(), contract(budgets=Budgets(exec=30.0, part=0.0)), mech=mech, vault=vault, specs=specs)
    assert not eng.revealed.get("bge_m3_cos") and r.ledger["part"]["settled"] == 0
    eng, r = run(b, make_catalog(), contract(budgets=Budgets(exec=30.0, part=5.0)), mech=mech, vault=vault, specs=specs)
    revealed = eng.revealed.get("bge_m3_cos", {})
    assert revealed  # at least the sample was paid for
    sample_paid = r.by_purpose.get("materialize_sample", 0.0)
    assert sample_paid == pytest.approx(2.0 * 16 / 64)
    if eng.scheme.name == "bge":
        assert r.ledger["part"]["settled"] == pytest.approx(2.0) and len(revealed) == 64
    else:
        assert len(revealed) == 16


# ---------------------------------------------------------------- quota substitute value
def test_quota_substitute_value_reduces_recheck_value():
    cat = make_catalog()
    pts0 = upgrade_unit_points("x", LO, 0.4, 0.4, 0.0, {REF: 1.0}, cat, 2.0, 1.0)
    pts1 = upgrade_unit_points("x", LO, 0.4, 0.4, 0.8, {REF: 1.0}, cat, 2.0, 1.0)
    g0 = pts0[0].G
    g1 = pts1[0].G if pts1 else 0.0
    # at μ = 0.8 the boundary is 0.6: the low decision flips to reject and the re-check value is
    # min{p (A - μ), (1-p)(F + μ)} instead of min{p A, (1-p) F}
    assert g0 == pytest.approx(min(0.4 * 2, 0.6 * 1))
    assert g1 == pytest.approx(min(0.4 * 1.2, 0.6 * 1.8))


# ---------------------------------------------------------------- structure exit
def test_structure_exit_after_realized_cost_exceeds_direct():
    b, _ = make_bundle(10)
    eng = Engine(contract(), make_catalog(), b, ReplayBackend(b), policy=OptimizerPolicy(), cost_model=CostModel(mode="static"))
    so = eng._struct_online("all", ("S1", LO, 4))
    so.n_groups, so.realized_cost, so.direct_equiv = 3, 3.2, 3.0
    eng._check_exit("all", ("S1", LO, 4))
    assert so.exited and "realized/direct" in so.exit_reason


# ---------------------------------------------------------------- baselines share the engine
def test_band_cascade_two_stage():
    b, _ = make_bundle(40, seed=13)
    cat = make_catalog()
    _, r = run(b, cat, contract(), policy=BandCascadePolicy(LO, REF, (0.3, 0.7), w=16), mech=Mechanisms(groups=(), partition=False, probe_alpha=0, calibration=False))
    ups = [w["wave"] for w in r.waves for x in w.get("requests", []) if x["purpose"] == "upgrade"]
    scans = [w["wave"] for w in r.waves for x in w.get("requests", []) if x["purpose"] == "scan"]
    assert ups and min(ups) > max(scans)  # upgrades only after the low-tier scan finished
    assert audit_result(r.to_json(), b).ok


def test_audit_detects_tampering():
    b, _ = make_bundle(30, seed=14)
    _, r = run(b, make_catalog(), contract(exec=20.0))
    doc = r.to_json()
    assert audit_result(doc, b).ok
    bad = dict(doc, returned=list(doc["returned"]) + [c for c in doc["decisions"] if c not in doc["returned"]][:1])
    assert not audit_result(bad, b).ok
    bad2 = dict(doc, ledger={k: dict(v) for k, v in doc["ledger"].items()})
    bad2["ledger"]["exec"]["settled"] += 1.0
    assert not audit_result(bad2, b).ok


def test_optimizer_full_run_audits_with_groups_and_limit():
    groups = [("S2", LO, tuple(f"c{i:03d}" for i in range(j, j + 4)), (0.9, 0.03, 0.03, 0.02, 0.01, 0.01)) for j in range(0, 80, 4)]
    groups += [("S1", LO, tuple(f"c{i:03d}" for i in range(j, j + 4)), (0.85, 0.15)) for j in range(80, 120, 4)]
    b, _ = make_bundle(160, seed=21, pos_rate=0.08, groups=groups)
    cat = make_catalog(structures={("S2", LO, 4): struct_stats("S2", LO, 4), ("S1", LO, 4): struct_stats("S1", LO, 4)}, pi=0.08)
    for limit in (None, 5):
        for budget in (15.0, 60.0):
            _, r = run(b, cat, contract(exec=budget, limit=limit), mech=Mechanisms(groups=(("S1", 4), ("S2", 4))))
            rep = audit_result(r.to_json(), b)
            assert rep.ok, rep.failures
            assert r.ledger["exec"]["settled"] <= budget * 1.0 + 1e-6
            if limit:
                assert len(r.returned) <= limit


# ---------------------------------------------------------------- post-freeze certification
def test_certification_uses_audit_budget_only():
    from system.v2.certify import CertSpec, certify, regret_bound

    b, _ = make_bundle(60, seed=31, pos_rate=0.4)
    cat = make_catalog()
    q = contract(limit=5, budgets=Budgets(exec=inf, audit=100.0))
    m, p = static_pointwise(LO)
    eng, r = run(b, cat, q, mech=m, params=p, policy=FixedTierPolicy(LO, w=64, stop_when_full=False))
    exec_before = r.ledger["exec"]["settled"]
    cert = certify(eng, r, CertSpec(epsilon=20.0, delta=0.1, seed=1))
    assert eng.ledger.settled("exec") == exec_before
    assert eng.ledger.settled("audit") == pytest.approx(cert.cost)
    assert cert.status in ("certified", "uncertified")
    assert cert.bound >= regret_bound(q.A, q.F, 5, len(r.returned), cert.known_fp)
    # exhaustive queries are not certified from the return set alone
    eng2, r2 = run(b, cat, contract(budgets=Budgets(audit=10.0)), mech=m, params=p, policy=FixedTierPolicy(LO, w=64))
    assert certify(eng2, r2, CertSpec(epsilon=1.0)).status == "not_applicable"


def test_catalog_reference_must_match_query_protocol():
    b, _ = make_bundle(10)
    from system.v2.contract import QueryContract, ReferenceProtocol

    q = QueryContract(reference=ReferenceProtocol(tier=REF, threshold=0.7, protocol="synth"))
    with pytest.raises(ValueError):
        Engine(q, make_catalog(), b, ReplayBackend(b), policy=OptimizerPolicy(), cost_model=CostModel(mode="static"))


def test_system_never_imports_eval():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2] / "system"
    bad = [p for p in root.rglob("*.py") if re.search(r"^\s*(from|import)\s+eval\b", p.read_text(), re.MULTILINE)]
    assert not bad, bad


# ---------------------------------------------------------------- CPU scheduling
def test_cpu_scheduling_scales_without_full_table_work():
    import time

    b, _ = make_bundle(4000, seed=41, pos_rate=0.1)
    cat = make_catalog(pi=0.1)
    t0 = time.process_time()
    _eng, r = run(b, cat, contract(exec=1500.0), mech=Mechanisms(groups=()))
    dt = time.process_time() - t0
    waves = r.stats["waves"]
    assert waves > 10
    assert dt / waves < 0.25, (dt, waves)  # generous bound; typical ~10-30 ms per wave


def test_cost_capped_plan_does_not_starve_scan_order():
    """Regression: a cheapest-first coverage plan must look past expensive items at the scan front."""
    b, _ = make_bundle(900, seed=51, pos_rate=0.2)
    exp = {f"c{i:03d}" for i in range(400)}
    cands = tuple(
        replace(c, features=(("bm25", 100.0 + int(c.candidate_id[1:])),)) if c.candidate_id in exp else c for c in b.candidates
    )
    acts = tuple(replace(a, tokens=20000, cost=a.cost * 20) if a.members[0] in exp and a.kind == "S0" else a for a in b.actions)
    b = replace(b, candidates=cands, actions=acts)
    q = contract(exec=600.0)
    m = Mechanisms(groups=(), partition=False, upgrades=False, adaptive_init_tier=False, init_tier=LO, tiers=(LO,))
    _, r = run(b, make_catalog(), q, mech=m)
    assert r.ledger["exec"]["settled"] > 0.9 * 600.0 or r.stop_reason == "domain_exhausted", (r.stop_reason, r.ledger["exec"])
