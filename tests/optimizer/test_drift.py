"""Account, sampling and transfer checks without access to a snapshot."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import permutations
from math import inf, nextafter

import pytest

from experiments.mechanisms.feedback import audit, fit_paid_pairs, receipts
from system.contract.compiler import Contract, UnsupportedContract
from system.contract.query import Budgets, Pool, QueryContract
from system.dm.records import ActionSpec, Observation
from system.execution.drift_routing import (
    DirectPair,
    Routing,
    SignalGate,
    Transfer,
    guarded_segments,
    local_map,
    route,
    strata,
)
from system.physical.tuning import LocalAccounts, affordable, compile_local
from system.physical.waves import Prices
from system.statistics.drift import AnytimeMean, Protection

LOW = "tdec_0p8b"
REF = "tdec_9b"


def test_tune_release_accounts_inflight_prior_settlement_and_pool():
    b = Budgets.from_total(20, tune_share=0.25)
    ledger = LocalAccounts(b)
    ledger.reserve("first", "exec", 15)
    ledger.reserve("pending", "tune", 2)
    ledger.reserve("paid", "tune", 2)
    ledger.settle("paid", 1)
    assert ledger.close_tuning() == 2
    assert b.exec == 15 and b.tune == 5
    assert ledger.available("exec") == 2
    assert ledger.close_tuning() == 0
    ledger.settle("pending", 1)
    assert ledger.available("exec") == 2
    with pytest.raises(RuntimeError):
        ledger.reserve("late", "tune", 0)
    with pytest.raises(ValueError):
        ledger.reserve("leak", "exec", nextafter(2, inf))
    ledger.reserve("final", "exec", 2)
    with pytest.raises(ValueError):
        ledger.reserve("final", "exec", 0)


def test_independent_tune_never_refunds_and_each_pool_still_binds():
    ledger = LocalAccounts(Budgets(exec=10, tune=5, pools=(Pool("gpu", ("exec", "tune"), 11),)))
    ledger.reserve("anchor", "tune", 4)
    ledger.settle("anchor", 3)
    assert ledger.available("exec") == 8 and ledger.close_tuning() == 0
    assert ledger.caps["exec"] == 10
    with pytest.raises(ValueError):
        ledger.reserve("too much", "exec", 9)
    ledger.reserve("exact", "exec", 8)
    with pytest.raises(RuntimeError):
        ledger.settle("exact", 9)
    assert ledger.overrun and ledger.settled["exec"] == 9
    with pytest.raises(RuntimeError):
        ledger.reserve("later", "exec", 0)


def test_compiler_preserves_tuning_and_refuses_mixed_or_unsupported_accounts():
    c = Contract(QueryContract(budgets=Budgets.from_total(2)))
    assert compile_local(c).contract == c
    with pytest.raises(UnsupportedContract):
        compile_local(Contract(QueryContract(budgets=Budgets.from_total(2, part_share=0.1))))
    with pytest.raises(UnsupportedContract):
        LocalAccounts(
            Budgets(
                exec=1,
                tune=1,
                units=tuple(
                    (a, "usd" if a == "tune" else "gpu_s")
                    for a in ("part", "tune", "audit", "exec")
                ),
            )
        )
    for x in (F(1, 10), F(-1, 3), F(1, 3), F(1, 2)):
        assert affordable(x) <= x < nextafter(affordable(x), inf)


def test_finite_anytime_inversion_and_remainder_over_every_order():
    for xs in set(permutations((0, 0, 0, 1, 1))):
        seq = AnytimeMean(F(1, 10), population=len(xs))
        for i, x in enumerate(xs, 1):
            seq.bit(x)
            a, b = seq.interval()
            assert a <= F(2, 5) <= b
            if i != len(xs):
                a, b = seq.interval(remaining=True)
                assert a <= F(sum(xs[i:]), len(xs) - i) <= b
        assert seq.interval() == (F(2, 5), F(2, 5))
        with pytest.raises(ValueError):
            seq.bit(0)
        with pytest.raises(ValueError):
            seq.interval(remaining=True)


def test_bias_and_weight_are_explicit_and_repeated_checks_are_joint():
    a = AnytimeMean(0.05, lower=-1, upper=2)
    with pytest.raises(ValueError, match="bias"):
        a.observe(0, prediction=0, weight=F(1, 6))
    with pytest.raises(ValueError, match="weight"):
        a.observe(0, prediction=0, weight=F(1, 5), bias=0)
    for _ in range(500):
        a.observe(1, prediction=1, weight=F(1, 6), bias=F(1, 4))
    lo, hi = a.interval()
    assert F(6, 10) < lo < F(3, 4) < F(5, 4) < hi < F(14, 10)
    b = AnytimeMean(0.05, population=500)
    for _ in range(250):
        b.bit(0)
    assert b.interval(remaining=True)[1] < F(1, 10)
    with pytest.raises(ValueError):
        b.bit(2)


def test_failure_margin_has_teeth_even_with_a_favorable_point_estimate():
    proof = Protection(F(7, 2), F(1, 20), 30, 2)
    assert proof.required == F(7, 2)
    assert proof.permits(-1, future=3) and not proof.permits(0, future=3)
    assert not proof.permits(None)
    assert not replace(proof, allowance=3).permits(-10)
    assert not Protection(0, 0.05, 1).permits(0)


def menu_fixture(n=600):
    menu, raw = {}, {}
    for i in range(n):
        c = f"c{i}"
        lo = ActionSpec(f"l{c}", "S0", LOW, (c,), 10 + i % 4, 1, fingerprint=f"lo-{c}")
        hi = ActionSpec(f"h{c}", "S0", REF, (c,), 10 + i % 4, 1, fingerprint=f"hi-{c}")
        menu[c] = DirectPair(lo, hi, i)
        raw[lo.key] = (0.02, 0.2, 0.45, 0.95)[i % 4]
        raw[hi.key] = int(i % 4 == 3)
    prices = Prices(lambda t, k, l, w: 1 if t == LOW else 2)
    prior = Transfer(
        "other", LOW, QueryContract().reference.key, (2, 1), (1, 0), (0.95, 0.95), (0.1, 0.3)
    )
    return menu, raw, prices, prior


def execute(name="reuse", share=0, *, cap=480, fail=False, extra=0):
    menu, raw, prices, source = menu_fixture()
    b = Budgets(exec=cap, tune=extra) if extra else Budgets.from_total(cap, tune_share=share)
    p = compile_local(
        Contract(QueryContract(budgets=b), risk="protected" if name == "protected" else "expected")
    )

    def read(batch):
        return tuple(
            Observation(a.key, (1 - raw[a.key], raw[a.key]), invalid=fail and a.tier == REF)
            for a in batch
        )

    def run(reader):
        return route(
            p,
            menu,
            prices,
            reader,
            program=name,
            fit_map=fit_paid_pairs,
            seed=12,
            source=None if name in ("random", "short") else source,
            allowance=60,
        )

    doc = run(read)
    if not fail:
        if not extra:
            audit(doc, menu, raw, prices, cap, name)
        remaining, blind = receipts(doc["waves"])
        assert run(blind) == doc and next(remaining, None) is None
    return doc


def test_common_production_and_no_hidden_reference_purchases():
    f, r, a, p = (execute("frozen"), execute(), execute("anchors", 0.05), execute("protected"))

    def first(d):
        return [w for w in d["waves"] if w["purpose"] in ("production", "verification")]

    assert first(f) == first(r) == first(a)
    assert f["waves"] == p["waves"]
    assert r["stats"]["first_alarm"] and r["stats"]["fit"]
    assert r["stats"]["pairs"] == r["stats"]["verification"]
    assert r["cost"]["tune"] == "0"
    assert a["stats"]["anchors"] and F(a["cost"]["tune"]) > 0
    assert sum(map(F, a["cost"].values())) <= 480
    assert a["stats"]["pairs"] > r["stats"]["pairs"]
    more = execute("anchors", extra=24)
    assert more["refund"] == "0" and sum(map(F, more["cost"].values())) > 480


def test_no_prior_budget_zero_failure_and_refund_paths():
    for name in ("short", "random", "frozen", "reuse", "protected"):
        assert not execute(name, cap=0)["waves"]
    a = execute("anchors", 0.05, cap=30)
    assert a["refund"] == "3/2" and not a["stats"]["anchors"]
    d = execute("reuse", fail=True)
    assert d["stats"]["status"] == "unidentified" and not d["stats"]["fit"]
    assert d["failed"] and d["cost"] == execute()["cost"]
    assert execute("protected", fail=True)["stats"]["protection"]["failed_sample"]


def test_gate_can_reverse_or_abstain_and_unseen_strata_do_not_enter_map():
    menu, _, _, prior = menu_fixture()
    lexical = strata({c: m.lexical for c, m in menu.items()})
    gate = SignalGate(prior, lexical, F(1, 20))
    gate.update({c: 1 - lexical[c] for c in menu}, 1 / 3, 1)
    assert gate.route() == ("separated_proxy", 0)
    gate = SignalGate(prior, lexical, F(1, 20))
    gate.update({c: 0 for c in menu}, 1 / 3, 1)
    assert gate.route() == ("fallback", None)
    assert local_map(dict.fromkeys(menu, 0.1), dict.fromkeys(menu, 1), 1 / 3, (1, 0), 4) == (
        None,
        (),
    )


def test_protected_replacement_cannot_spend_missing_support_or_missing_slack():
    p = compile_local(Contract(QueryContract(budgets=Budgets(exec=3)))).terminal
    groups = [[], list(range(400)), list(range(400, 800)), []]
    labels = {c: int(c < 400) for c in (*range(200), *range(400, 600))}
    delta = F(1, 20)
    changes, record = guarded_segments(p, groups, labels, delta, 80)
    assert changes == {1: True, 2: False} and record["delta_span"] == "80"
    assert not guarded_segments(p, groups, labels, delta, 79)[0]
    assert not guarded_segments(p, groups, {}, delta, 80)[0]
    with pytest.raises(ValueError, match="prefix"):
        guarded_segments(p, groups, {2: 1}, delta, 80)


def test_incompatible_scopes_and_early_disclosure_are_refused():
    menu, _, prices, prior = menu_fixture()
    p = compile_local(Contract(QueryContract(budgets=Budgets(exec=100))))
    with pytest.raises(ValueError, match="cold"):
        route(p, menu, prices, None, program="short", seed=0, source=prior)
    with pytest.raises(ValueError, match="incompatible"):
        route(p, menu, prices, None, program="reuse", seed=0, source=replace(prior, tier=REF))
    with pytest.raises(ValueError, match="dispatch"):
        route(p, menu, prices, receipts([])[1], program="reuse", seed=0, source=prior)
    with pytest.raises(ValueError):
        Routing(production_share=1)
    with pytest.raises(UnsupportedContract):
        route(p, menu, prices, None, program="protected", seed=0, source=prior)


def test_protection_checks_the_sampling_unit_and_additive_domain_before_dispatch():
    menu, _, prices, prior = menu_fixture()
    q = QueryContract(budgets=Budgets(exec=100))
    p = compile_local(Contract(q, risk="protected"))
    with pytest.raises(ValueError, match="negative"):
        route(p, menu, prices, None, program="protected", seed=0, source=prior, allowance=-1)
    delta = F(1, 20)
    for groups, bits in [
        ([[], [], []], {}),
        ([[], [1], [1], []], {1: 1}),
        ([[], [1], [2], []], {3: 0}),
    ]:
        with pytest.raises(ValueError, match="disjoint"):
            guarded_segments(p.terminal, groups, bits, delta, 10)
    quota = compile_local(Contract(replace(q, limit=1)))
    with pytest.raises(UnsupportedContract):
        guarded_segments(quota.terminal, [[], [1], [2], []], {1: 1}, delta, 10)
    gate = SignalGate(prior, {"x": 0, "y": 0, "z": 1}, delta)
    gate.update({"x": 0.3}, 1 / 3, 1)
    with pytest.raises(ValueError, match="fresh"):
        gate.update({"x": 0.3}, 1 / 3, 2)
    gate.update({"y": float("nan")}, 1 / 3, 2)
    assert gate.route() == ("unidentified", None)
