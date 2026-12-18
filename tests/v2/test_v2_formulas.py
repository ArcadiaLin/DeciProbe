"""Unit tests of the closed-form rules (系统描述 §1.1, §1.3, §3.1, §3.2, §3.3, §4.1)."""

from itertools import combinations
from math import inf

import numpy as np
import pytest

from system.v2 import utility as U
from system.v2.frontier import PlanPoint, allocate, standalone_gain, upper_hull


# ---------------------------------------------------------------- §1.1 utility
def test_utility_and_decomposition():
    labels = {"a": 1, "b": 1, "c": 0, "d": 1}
    # K = 10 with only 3 positives: returning all three positives removes the shortfall loss
    assert U.utility(["a", "b", "d"], labels, 10, 1, 1, 1) == 3
    assert U.utility(["a", "c"], labels, inf, 1, 1, 1) == 1 - 1 - 2
    A, F = 2.0, 1.0
    for R in (["a"], ["a", "c"], ["b", "c", "d"]):
        lhs = U.utility(R, labels, inf, 1, 1, 1)
        rhs = sum(U.g(labels[i], A, F) for i in R) - 1 * min(inf, sum(labels.values()))
        assert lhs == pytest.approx(rhs)


def test_paired_difference_symmetric_difference_only():
    labels = {"a": 1, "b": 0, "c": 1}
    A, F = 2.0, 1.0
    d = U.paired_difference(["a", "b"], ["a", "c"], labels, A, F)
    full = U.utility(["a", "b"], labels, inf, 1, 1, 1) - U.utility(["a", "c"], labels, inf, 1, 1, 1)
    assert d == pytest.approx(full)
    assert U.paired_difference(["a"], ["a"], labels, A, F) == 0.0


# ---------------------------------------------------------------- §1.3 admission, μ
def test_tau_examples_from_paper():
    assert U.tau_K(0.0, 2.0, 1.0) == pytest.approx(1 / 3)
    assert U.tau_K(0.8, 2.0, 1.0) == pytest.approx(0.6)


def test_admission_index_topk_and_mu():
    idx = U.AdmissionIndex(K=2)
    for cid, g in {"a": 1.0, "b": 0.8, "c": 0.5, "d": -0.2, "e": 0.0}.items():
        idx.update(cid, g)
    assert idx.returned() == ("a", "b")
    assert idx.V() == pytest.approx(1.8)
    # μ_{-a}: a is in the top-K, so the replacement is the third best (0.5)
    assert idx.mu_minus("a") == pytest.approx(0.5)
    # μ for an outsider is the K-th best
    assert idx.mu_minus("c") == pytest.approx(0.8)
    assert idx.mu_K() == pytest.approx(0.8)
    idx.update("a", None)
    assert idx.returned() == ("b", "c")
    # fewer than K positives -> μ = 0
    j = U.AdmissionIndex(K=5)
    j.update("x", 0.3)
    assert j.mu_minus("y") == 0.0
    assert U.AdmissionIndex(K=inf).mu_minus("x") == 0.0
    # zero gain admissible, ties by id
    z = U.AdmissionIndex(K=2)
    z.update("b", 0.0)
    z.update("a", 0.0)
    assert z.returned() == ("a", "b")


def test_topk_with_pseudo_matches_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(200):
        E = np.sort(rng.uniform(0, 2, rng.integers(0, 8)))[::-1]
        pseudo = [(float(rng.uniform(0, 2)), float(rng.integers(0, 4))) for _ in range(rng.integers(0, 3))]
        K = int(rng.integers(1, 10))
        vals = list(E) + [v for v, n in pseudo for _ in range(int(n))]
        brute = sum(sorted(vals, reverse=True)[:K])
        got = U.topk_sum_with_pseudo(E, np.cumsum(E) if len(E) else np.zeros(0), pseudo, K)
        assert got == pytest.approx(brute)


# ---------------------------------------------------------------- §3.1 values
def test_G_first_cases():
    A, F = 2.0, 1.0
    # perfect signal: p (A - μ)
    assert U.G_first(0.3, 1.0, 0.0, 0.0, A, F) == pytest.approx(0.6)
    assert U.G_first(0.3, 1.0, 0.0, 0.5, A, F) == pytest.approx(0.3 * 1.5)
    # uninformative signal: max(0, g(p) - μ)
    assert U.G_first(0.5, 0.5, 0.5, 0.0, A, F) == pytest.approx(max(0, U.g(0.5, A, F)))
    # each branch takes its positive part
    p, h1, f1 = 0.2, 0.8, 0.1
    expect = max(0, p * h1 * A - (1 - p) * f1 * F) + max(0, p * (1 - h1) * A - (1 - p) * (1 - f1) * F)
    assert U.G_first(p, h1, f1, 0.0, A, F) == pytest.approx(expect)


def test_r_K_and_reference_upgrade_identity():
    A, F = 2.0, 1.0
    for p in (0.1, 0.3, 0.5, 0.9):
        for mu in (0.0, 0.4):
            tau = U.tau_K(mu, A, F)
            low_acc = p >= tau
            dp, dm = U.transition_deltas(p, low_acc, 1.0, 0.0)  # reference resolves Y exactly
            assert U.G_up(dp, dm, mu, A, F) == pytest.approx(U.r_K(p, mu, A, F))


def test_noisy_upgrade_can_be_negative_and_shares_denominator():
    A, F = 2.0, 1.0
    # accepted item, high tier rejects true positives often: introduces errors
    dp, dm = U.transition_deltas(0.9, True, 0.3, 0.2)
    assert dp == pytest.approx(-0.9 * 0.7) and dm == pytest.approx(0.1 * 0.8)
    assert U.G_up(dp, dm, 0.0, A, F) < 0
    # rejected item: FN->TP minus TN->FP
    dp, dm = U.transition_deltas(0.2, False, 0.9, 0.1)
    assert dp == pytest.approx(0.18) and dm == pytest.approx(-0.08)


# ---------------------------------------------------------------- §3.2 structure cost
def test_shared_cost_identity_and_conditions():
    for c0, c1, Ls, Lm, k in [(0.01, 1e-5, 3000, 100, 4), (0.02, 2e-5, 200, 400, 8)]:
        sigma = U.shared_cost_fraction(c0, c1, Ls, Lm)
        rho = U.rho_phys_affine(c0, c1, Ls, Lm, k)
        assert rho == pytest.approx(1 - sigma * (1 - 1 / k))
        q = 0.5 * sigma * (1 - 1 / k)
        assert U.saving_condition_existence(rho, q) == (q < sigma * (1 - 1 / k))
        assert U.saving_condition_witness(rho, 0.1, 0.05, k) == (0.1 / k + 0.05 < sigma * (1 - 1 / k))
    assert U.expected_group_cost(1.0, [1, 2], [0.5, 0.25]) == pytest.approx(2.0)
    assert U.iid_open_probability(0.1, 4) == pytest.approx(1 - 0.9**4)


def test_skip_delta():
    A, F = 2.0, 1.0
    assert U.skip_utility_delta(3, 1, A, F) == pytest.approx(3 * F - 1 * A)
    k, p, r0, r1 = 8, 0.1, 0.02, 0.3
    assert U.expected_skip_delta(k, p, r0, r1, A, F) == pytest.approx(k * (F * (1 - p) * r0 - A * p * r1))


# ---------------------------------------------------------------- §1.1 floors
def test_expected_min_K_M():
    assert U.expected_min_K_M(10.0, 4.0, inf) == 10.0
    assert U.expected_min_K_M(10.0, 0.0, 6) == 6.0
    v = U.expected_min_K_M(10.0, 9.0, 10)
    assert 7.0 < v < 10.0
    rng = np.random.default_rng(0)
    m = rng.binomial(200, 0.05, 200000)
    assert U.expected_min_K_M(10.0, 200 * 0.05 * 0.95, 12) == pytest.approx(np.minimum(m, 12).mean(), abs=0.1)


# ---------------------------------------------------------------- §4.1 batch
def test_eta_and_fill():
    assert U.n_fill(10, 4, 0.2) == 30
    assert U.n_fill(10, 4, 0.01) == 120  # floor 0.05
    assert U.eta_K(64, 10, 4, 0.2) == pytest.approx(30 / 64)
    assert U.eta_K(64, 10, 9, 0.9) == pytest.approx(0.15)
    assert U.eta_K(4, inf, 0, 0.2) == 1.0
    assert U.eta_K(4, 10, 10, 0.2) == 1.0


# ---------------------------------------------------------------- §3.3 frontier and λ
def P(u, name, G, C):
    return PlanPoint(u, name, G, C)


def test_upper_hull_and_slopes():
    pts = [P("b", "x", 1.0, 1.0), P("b", "y", 1.5, 2.0), P("b", "z", 1.6, 4.0), P("b", "dom", 0.5, 3.0), P("b", "lin", 1.2, 1.5)]
    h = upper_hull(pts, "b")
    assert [p.name for p in h] == ["defer", "x", "y", "z"]


def test_lambda_zero_when_all_affordable():
    hulls = {"a": upper_hull([P("a", "x", 2, 1)], "a"), "b": upper_hull([P("b", "y", 1, 1)], "b")}
    al = allocate(hulls, D=5.0)
    assert al.lam == 0.0 and al.value == pytest.approx(3.0)


def test_lambda_first_unpayable_slope():
    hulls = {"a": upper_hull([P("a", "x", 3, 1)], "a"), "b": upper_hull([P("b", "y", 2, 2), P("b", "z", 2.5, 4)], "b")}
    al = allocate(hulls, D=2.0)  # pays a (slope 3) then half of b's first increment (slope 1)
    assert al.lam == pytest.approx(1.0)
    assert al.value == pytest.approx(3 + 0.5 * 2)
    assert al.partial[0] == "b"


def test_lambda_threshold_example_from_paper():
    # a reduction saving 3 cost units at 0.6 utility loss is worth it only if λ > 0.2
    for lam, ok in ((0.1, False), (0.3, True)):
        delta = (-0.6) + lam * 3.0
        assert (delta > 0) == ok


def test_floor_mode_lambda():
    hulls = {"a": upper_hull([P("a", "x", 3, 1)], "a"), "b": upper_hull([P("b", "y", 2, 2)], "b")}
    al = allocate(hulls, D=inf, need=4.0)
    assert al.feasible and al.lam == pytest.approx(1.0) and al.value == pytest.approx(4.0)
    al = allocate(hulls, D=inf, need=10.0)
    assert not al.feasible


def test_joint_quota_counts_shared_slots_once():
    # two buckets each expecting 2 admits of value 1 with K = 2: joint value is 2, not 4
    a = PlanPoint("a", "x", standalone_gain(((1.0, 2.0),), 0.0, 2), 1.0, admits=((1.0, 2.0),))
    b = PlanPoint("b", "y", standalone_gain(((1.0, 2.0),), 0.0, 2), 1.0, admits=((1.0, 2.0),))
    al = allocate({"a": upper_hull([a], "a"), "b": upper_hull([b], "b")}, D=10.0, K=2)
    assert al.value == pytest.approx(2.0)


def test_combinations_sanity():
    assert len(list(combinations(range(4), 2))) == 6
