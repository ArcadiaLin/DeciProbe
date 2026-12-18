"""Unit tests: ledger reservations, MAP calibration, anchor selection, gates, catalog lookups."""

import numpy as np
import pytest

from system.v2.budget import Ledger
from system.v2.calibration import SEGMENT_PRIORITY, AnchorSelector, map_fit, segment_of
from system.v2.contract import Budgets, Pool, QueryContract
from system.v2.gates import existence, witness_gate
from system.v2.utility import logit

from .v2_synth import make_catalog, struct_stats


# ---------------------------------------------------------------- §4.2 ledger
def test_reservation_states_and_cap():
    L = Ledger(Budgets(exec=10.0))
    assert L.reserve("g", "exec", 3.0, purpose="group", followup=("commit:g", 1.0))
    b = L.balance("exec")
    assert (b.new, b.committed) == (3.0, 1.0)
    assert not L.reserve("x", "exec", 6.5, purpose="scan")  # 3 + 1 + 6.5 > 10
    assert L.reserve("x", "exec", 6.0, purpose="scan")
    L.launch(["g", "x"])
    assert L.balance("exec").inflight == 9.0
    L.settle("g", 2.5)
    assert L.balance("exec").settled == 2.5
    # commitment drawn for a verification, shortfall must fit the free balance
    L.settle("x", 6.0)
    assert L.draw_commitment("commit:g", "v1", 1.2, purpose="verify")
    assert L.balance("exec").committed == pytest.approx(0.0)
    L.launch(["v1"])
    L.settle("v1", 1.2)
    L.release("commit:g")
    s = L.balance("exec")
    assert s.settled == pytest.approx(9.7) and s.inflight == s.committed == s.new == 0
    assert L.used("exec") <= 10.0


def test_commitment_adjust_and_release():
    L = Ledger(Budgets(exec=5.0))
    assert L.commit("c", "exec", 1.0)
    assert L.adjust_commitment("c", 3.0)
    assert not L.adjust_commitment("c", 6.0)
    assert L.release("c") == 3.0
    assert L.available("exec") == 5.0


def test_independent_accounts_no_borrowing_and_pools():
    L = Ledger(Budgets(exec=1.0, tune=2.0))
    assert not L.reserve("a", "exec", 1.5, purpose="scan")
    assert L.reserve("t", "tune", 1.5, purpose="anchor")
    assert L.available("exec") == 1.0
    P = Ledger(Budgets(exec=5.0, tune=5.0, pools=(Pool("total", ("exec", "tune"), 6.0),)))
    assert P.reserve("a", "exec", 4.0, purpose="scan")
    assert P.available("tune") == pytest.approx(2.0)
    assert not P.reserve("t", "tune", 2.5, purpose="anchor")


def test_from_total_reserves_shares():
    b = Budgets.from_total(10.0, tune_share=0.1, audit_share=0.2)
    assert b.exec == pytest.approx(7.0) and b.tune == pytest.approx(1.0) and b.audit == pytest.approx(2.0)
    L = Ledger(b)
    assert L.available("exec") == pytest.approx(7.0)


def test_mixed_units_cannot_pool():
    with pytest.raises(ValueError):
        Budgets(exec=1.0, tune=1.0, units=(("part", "gpu_s"), ("exec", "gpu_s"), ("tune", "usd"), ("audit", "gpu_s")), pools=(Pool("x", ("exec", "tune"), 2.0),))


def test_overrun_recorded_and_extra_tracking():
    L = Ledger(Budgets(exec=1.0))
    L.reserve("p", "exec", 0.4, purpose="probe_group", extra=True)
    L.reserve("s", "exec", 0.5, purpose="scan")
    assert L.extra_used() == pytest.approx(0.4)
    L.launch(["p", "s"])
    L.settle("p", 0.4)
    L.settle("s", 0.8)  # drift beyond the predicted charge
    assert L.overruns and L.overruns[0][1] == "exec"


def test_contract_validation_and_modes():
    with pytest.raises(ValueError):
        QueryContract(utility_floor=1.0, epsilon_ref=0.1)
    with pytest.raises(ValueError):
        QueryContract(limit=-1)
    assert QueryContract().mode == "budget"
    assert QueryContract(utility_floor=3.0).mode == "utility"
    assert QueryContract(utility_floor=3.0, budgets=Budgets(exec=2.0)).mode == "dual"
    q = QueryContract(r_tp=1, l_fp=2, l_fn=3)
    assert (q.A, q.F) == (4, 2)


# ---------------------------------------------------------------- §5.2 MAP
def test_map_without_anchors_returns_prior():
    fit = map_fit(np.zeros(0), np.zeros(0), np.array([0.1, -0.2]), np.eye(2) * 0.3)
    assert fit.theta == pytest.approx((0.1, -0.2))


def test_map_approaches_mle_with_weak_prior():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 3000)
    true = (0.5, -1.0)
    y = (rng.random(3000) < 1 / (1 + np.exp(-((1 + true[0]) * z + true[1])))).astype(float)
    fit = map_fit(z, y, np.zeros(2), np.eye(2) * 1e6)
    assert fit.theta[0] == pytest.approx(true[0], abs=0.15)
    assert fit.theta[1] == pytest.approx(true[1], abs=0.15)
    assert fit.interior
    assert np.all(np.linalg.eigvalsh(np.array(fit.hessian)) > 0)


def test_map_prior_regularizes_small_samples_and_keeps_order():
    z = np.array([-1.0, 0.0, 1.0])
    y = np.array([1.0, 1.0, 0.0])  # anti-monotone evidence
    fit = map_fit(z, y, np.zeros(2), np.eye(2) * 0.05)
    assert abs(fit.theta[0]) < 0.5 and abs(fit.theta[1]) < 0.5
    strong = map_fit(np.repeat(z, 200), np.repeat(y, 200), np.zeros(2), np.eye(2) * 100)
    assert 1 + strong.theta[0] >= 1e-3 - 1e-12  # Θ keeps the map order-preserving


def test_anchor_segments_and_round_robin():
    A, F = 2.0, 1.0
    zs = logit(F / (A + F))
    assert [segment_of(zs + d, zs) for d in (-2, -0.5, 0.5, 2)] == [0, 1, 2, 3]
    assert SEGMENT_PRIORITY[:2] == (1, 2)
    sel = AnchorSelector(A, F, seed=1, batch=4)
    pools = {
        "b0": {"t": [(f"x{i}", zs + d) for i, d in enumerate((-2, -0.5, 0.5, 2, 3))]},
        "b1": {"t": [(f"y{i}", zs + d) for i, d in enumerate((-0.4, 0.3))]},
    }
    picks = sel.select(pools)
    assert len(picks) == 4
    assert {b for b, _, _ in picks} == {"b0", "b1"}  # rotates across buckets
    first_b0 = next(c for b, _, c in picks if b == "b0")
    assert first_b0 == "x1"  # nearest segment below the boundary first
    assert len({c for _, _, c in picks}) == 4


# ---------------------------------------------------------------- §2.3 gates
def test_existence_gate():
    assert existence(0.7, (0, 2), 0.5).verify == (0, 2)
    r = existence(0.2, (0, 2), 0.5)
    assert r.verify == () and r.branch == "closed"
    assert existence(None, (1,), 0.5).verify == (1,)  # invalid -> pointwise fallback


def test_witness_gate_branches():
    fresh = (0, 1, 2)
    assert witness_gate((0.95, 0.02, 0.01, 0.01, 0.01), fresh, 0.9, 0.95).branch == "close"
    r = witness_gate((0.3, 0.05, 0.6, 0.03, 0.02), fresh, 0.9, 0.85)
    assert r.branch == "one" and r.verify == (1,) and r.witness == 1
    # witness already judged: nothing to verify but the branch is still 'one'
    r = witness_gate((0.3, 0.05, 0.6, 0.03, 0.02), (0, 2), 0.9, 0.85)
    assert r.verify == () and r.witness == 1
    assert witness_gate((0.2, 0.1, 0.1, 0.1, 0.5), fresh, 0.9, 0.95).verify == fresh
    assert witness_gate(None, fresh, 0.9, 0.95).verify == fresh
    # ties broken by listed order (empty first)
    assert witness_gate((0.4, 0.4, 0.1, 0.05, 0.05), fresh, 0.3, 0.95).branch == "close"


# ---------------------------------------------------------------- catalog lookups
def test_structure_stats_mixture():
    st = struct_stats("S1", "tdec_0p8b", 4)
    bp = st.branch_probs(0.0)
    assert bp["open"] == pytest.approx(0.1)
    assert st.branch_probs(1.0)["open"] == pytest.approx(1.0)
    r1 = st.skip_rates(0.2, 1, 0.3)
    assert 0 <= r1 <= 0.05


def test_catalog_reference_tier_is_exact():
    cat = make_catalog()
    assert cat.h1f1("tdec_9b", 0.4) == (1.0, 0.0)
    assert cat.hi_accept("tdec_0p8b", "tdec_9b", 0.3, 1, 0.4) == 1.0
    h, f = cat.h1f1("tdec_0p8b", 1 / 3)
    assert h > f
    cat2 = type(cat).from_json(cat.to_json() | {"version": cat.version})
    assert cat2.version == cat.version
