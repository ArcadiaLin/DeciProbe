"""Structure net value, catalog maintenance and the external calibration adapter."""

from math import inf

import numpy as np
import pytest

from system.v2.catalog_build import fit_logistic
from system.v2.extensions import REGISTRY, PricedExternalOracle
from system.v2.layer1 import StructOnline, m0_size, shrunk_selectivity
from system.v2.maintenance import maintain
from system.v2.valuation import (
    ValuationParams,
    reduced_point,
    scan_point,
    signal_branches,
    structure_estimate,
)

from .v2_synth import LO, make_catalog, struct_stats


def test_reduced_plan_net_value_matches_formula():
    cat = make_catalog()
    A, F, pi, mu = 2.0, 1.0, 0.3, 0.0
    st = struct_stats("S1", LO, 4)
    est = structure_estimate(st, None, pi, 1 / 3, 4, ValuationParams(conservative_z=0.0))
    n_mem, rest = 40, 0
    c_dir = 1.0
    c_groups = 10 * 0.6 + est.q_verify * n_mem * c_dir
    red = reduced_point("b", est, n_mem, c_groups, rest, 0.0, pi, mu, cat, A, F, inf, None, 0.0)
    d = scan_point("b", LO, n_mem, n_mem * c_dir, pi, mu, cat, A, F, inf, None)
    _, _gfirst, (h1, f1, _) = signal_branches(pi, LO, mu, cat, A, F)
    r1, r0 = min(est.r1, h1), min(est.r0, f1)
    expect_dG = n_mem * ((F + mu) * (1 - pi) * r0 - (A - mu) * pi * r1)
    assert red.G - d.G == pytest.approx(expect_dG)
    for lam in (0.0, 0.05, 1.0):
        delta = (red.G - d.G) + lam * (d.C - red.C)
        assert delta == pytest.approx(expect_dG + lam * (n_mem * c_dir - c_groups))
    # the sign of Ĝ_s - Ĝ_d is not fixed: skipped low-tier positives may be reference negatives
    # where the direct plan would not admit (Ĝ_first branch negative) skipping changes nothing
    lo_pi = 0.05
    est2 = structure_estimate(st, None, lo_pi, 1 / 3, 4, ValuationParams(conservative_z=0.0))
    red2 = reduced_point("b", est2, n_mem, c_groups, rest, 0.0, lo_pi, mu, cat, A, F, inf, None, 0.0)
    d2 = scan_point("b", LO, n_mem, n_mem * c_dir, lo_pi, mu, cat, A, F, inf, None)
    assert red2.G == pytest.approx(d2.G)


def test_online_counts_shift_fallback_estimate():
    st = struct_stats("S1", LO, 4)
    vp = ValuationParams(conservative_z=0.0, struct_prior_n=4)
    base = structure_estimate(st, None, 0.05, 1 / 3, 4, vp).q_verify
    so = StructOnline()
    so.n_groups = 20
    so.branches["open"] = 20
    hi = structure_estimate(st, so, 0.05, 1 / 3, 4, vp).q_verify
    assert hi > base and hi == pytest.approx((4 * base + 20) / 24)


def test_m0_and_shrinkage():
    assert m0_size(500) == 16 and m0_size(2500) == 50 and m0_size(25000) == 64 and m0_size(10) == 10
    assert shrunk_selectivity(8, 0.1, [1, 0, 0, 0]) == pytest.approx((0.8 + 1) / 12)


class _Run:
    def __init__(self, ver, structs, fits, waves):
        self.provenance = {"catalog_version": ver}
        self.stats = {"structs": structs, "map_fits": fits}
        self.waves = waves

    def digest(self):
        return str(id(self))


def test_catalog_maintenance_beta_and_gaussian_update():
    cat = make_catalog(structures={("S1", LO, 4): struct_stats("S1", LO, 4)})
    H = [[50.0, 5.0], [5.0, 40.0]]
    r = _Run(
        cat.version,
        {"b0|S1|tdec_0p8b|4": {"paired_closed": 10, "paired_closed_pos": 2}},
        {"b0|tdec_0p8b": {"theta": [0.2, -0.3], "hessian": H, "interior": True}},
        [{"predicted_cost": 1.0, "actual_cost": 1.1}, {"predicted_cost": 2.0, "actual_cost": 2.0}],
    )
    new = maintain(cat, [r], source_ids=["q1"])
    st0, st1 = cat.structures["S1", LO, 4], new.structures["S1", LO, 4]
    assert st1.risk_alpha == st0.risk_alpha + 2 and st1.risk_beta == st0.risk_beta + 8
    m, cov = new.map_prior[LO]
    assert m == pytest.approx([0.2, -0.3]) and cov == pytest.approx(np.linalg.inv(np.array(H)))
    assert new.parent == cat.version and new.version != cat.version
    duplicate = maintain(cat, [r, r], source_ids=["q1", "q1"])
    assert duplicate.version == new.version
    # the same evidence is never applied twice
    again = maintain(new, [_Run(new.version, r.stats["structs"], {}, [])], source_ids=["q1"])
    assert again.structures["S1", LO, 4].risk_alpha == st1.risk_alpha
    with pytest.raises(ValueError):
        maintain(cat, [_Run("other", {}, {}, [])], source_ids=["q2"])


def test_external_oracle_requires_validated_mapping():
    class Svc:
        unit = "usd"

        def judge(self, cids):
            return {c: 0.7 for c in cids}, 0.01 * len(cids)

    o = PricedExternalOracle(Svc(), budget=0.05)
    assert o.query(["a", "b"]) == {"a": 0.7, "b": 0.7} and o.unit == "usd"
    with pytest.raises(PermissionError):
        o.as_reference_probability(0.7)
    with pytest.raises(RuntimeError):
        o.query(["c", "d", "e", "f"])
    o.validated_mapping = lambda s: 0.5 * s
    assert o.as_reference_probability(0.7) == pytest.approx(0.35)
    assert set(REGISTRY) == {"S1", "S2", "S4"}


def test_logistic_fit_recovers_parameters():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1.5, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(2.0 * x - 1.0)))).astype(float)
    a, b = fit_logistic(x, y)
    assert a == pytest.approx(2.0, abs=0.15) and b == pytest.approx(-1.0, abs=0.15)
