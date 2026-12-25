"""Controlled quotes and responses only. No external SDK or transport."""

from dataclasses import replace
from fractions import Fraction as F
from math import inf, nan

import pytest

from system.contract.compiler import Contract, UnsupportedContract, compile_contract
from system.contract.query import Budgets, QueryContract, ReferenceProtocol
from system.dm.records import ActionSpec, Observation
from system.physical.waves import Prices
from system.statistics.heterogeneous import (
    Aligned,
    Caps,
    DecisionOrder,
    DecisionSession,
    Grant,
    MixedLedger,
    OrderReceipt,
    Resources,
    Slot,
    SlotReading,
    Tariff,
    require_item_audit,
)

X = Slot("first", "x", "First?", 10, allow_direct=True)
Y = Slot("second", "y", "Second?", 20, ("yes", "no"), 0, False)
Z = Slot("third", "z", "Third?", 30, allow_direct=True)
MQ = DecisionOrder(
    "gemini-decision-2", "rev-1", "binary-v1", "template-v1", "shared", 100, (X, Y, Z), "q"
)
FP = MQ.fingerprint
TARIFF = Tariff(F(1, 10))
COST = TARIFF.quote(MQ)
CAL = Aligned(FP, ReferenceProtocol(), "synthetic validation fixture", (1, 0))
X1 = SlotReading("first", (0, 1))
Y1 = SlotReading("second", (1, 0))


def session(scope="hybrid", *, evidence="any_direct", account="exec", domain="xyz", order=MQ):
    p = compile_contract(
        Contract(QueryContract(limit=1, budgets=Budgets(exec=2)), evidence=evidence)
    )
    cap = Resources(2, COST.usd)
    return DecisionSession(
        p,
        MixedLedger(Caps(cap), {account: cap}),
        TARIFF,
        domain=frozenset(domain),
        grant=Grant(scope, {order.fingerprint}),
    )


def test_independent_caps_pool_and_rate_cannot_discard_each_other():
    limits = Caps(Resources(1, 1))
    assert limits.permits(Resources(1, 1))
    with pytest.raises(ValueError, match="rate"):
        limits.dollars(Resources(0, 1))
    with pytest.raises(ValueError):
        Caps(Resources(1, 1), total_usd=1)
    merged = Caps(Resources(1, 1), 3600, 2)
    assert merged.dollars(Resources(2, 0)) == 2
    assert not merged.permits(Resources(2, 0))
    assert not merged.permits(Resources(0, 2))
    assert not replace(merged, total_usd=1).permits(Resources(1, 1))
    assert Caps(Resources(1, 1), F(3, 2)).dollars(Resources(1, 0)) == F(1, 2400)
    with pytest.raises(ValueError):
        Resources(nan, 1)
    with pytest.raises(ValueError):
        Caps(Resources(), inf)


def test_hold_and_actual_across_two_initiating_accounts():
    cap = Resources(2, 3)
    b = MixedLedger(Caps(cap), {"exec": cap, "tune": Resources(0, 2)})
    b.reserve("t", Resources(0, 2), account="tune")
    with pytest.raises(ValueError):
        b.reserve("x", Resources(2, 2))
    b.settle("t", Resources(0, 1))
    b.reserve("x", Resources(2, 2))
    assert b.used() == cap
    with pytest.raises(RuntimeError):
        b.settle("x", Resources(2, 3))
    assert b.overrun and b.used() == Resources(2, 4)
    with pytest.raises(ValueError):
        b.reserve("other", Resources())


def test_single_vs_multi_quote_order_fingerprint_and_auth():
    assert MQ.tokens == 160 and MQ.separate_tokens == 360 and COST.usd == F(16, 10**6)
    assert replace(MQ, slots=(X,)).kind == "Decision" and MQ.kind == "MultiQ"
    assert sum(TARIFF.quote(replace(MQ, slots=(s,))).usd for s in MQ.slots) == F(36, 10**6)
    changes = [
        {"slots": (Y, X, Z)},
        {"slots": (replace(X, candidate="another"), Y, Z)},
        {"slots": (replace(X, options=("yes", "no")), Y, Z)},
        {"slots": (replace(X, allow_direct=False), Y, Z)},
        {"slots": (replace(X, question="Changed?"), Y, Z)},
        {"revision": "rev-2"},
        {"shared_input": "other"},
        {"threshold": F(2, 3)},
        {"protocol": "new"},
        {"tie": "gt"},
        {"reuse_scope": "elsewhere"},
        {"model": "gemini-decision-1"},
    ]
    for change in changes:
        altered = replace(MQ, **change)
        assert altered.fingerprint != FP
        with pytest.raises(PermissionError):
            session().reserve(altered)
    with pytest.raises(PermissionError):
        session("local_only").reserve(MQ)
    with pytest.raises(ValueError, match="domain"):
        session(domain="xy").reserve(MQ)
    with pytest.raises(ValueError):
        replace(MQ, slots=(X, X))
    with pytest.raises(ValueError):
        Tariff(0, max_tokens=159).quote(MQ)
    with pytest.raises(ValueError):
        Tariff(0, max_questions=2).quote(MQ)


def test_partial_result_reordered_and_atomic_payment_and_repair():
    s = session()
    t = s.reserve(MQ, mapping=CAL)
    assert s.ledger.used() == COST and t == FP
    with pytest.raises(RuntimeError, match="outstanding"):
        s.freeze()
    results = s.settle(t, OrderReceipt(t, COST.usd, (Y1, X1)))
    assert [r.candidate for r in results] == list("xyz")
    assert [r.status for r in results] == ["aligned_direct", "information_only", "missing"]
    assert results[1].positive and not results[1].eligible
    assert s.ledger.used() == COST and len(s.ledger.paid) == 1
    with pytest.raises(ValueError):
        s.settle(t, OrderReceipt(t, 0))
    with pytest.raises(ValueError):
        s.reserve(MQ)
    batch = [
        ActionSpec(c, "S0", ReferenceProtocol().tier, (c,), 120, 1, fingerprint=c)
        for c in ("x", "z")
    ]
    s.reference_wave(
        batch, Prices(lambda *_: 1), lambda _: (Observation("x", (1, 0)), Observation("z", (0, 1)))
    )
    assert s.freeze() == ("z",)
    assert s.ledger.used() == Resources(2, COST.usd)


@pytest.mark.parametrize(
    "receipt",
    [
        OrderReceipt(FP, COST.usd, (X1,), failure="timeout"),
        OrderReceipt("wrong-layout", COST.usd, (X1,)),
        OrderReceipt(FP, COST.usd, (X1, SlotReading("alien", (0, 1)))),
        OrderReceipt(FP, COST.usd, (X1, X1)),
        OrderReceipt(FP, COST.usd, (SlotReading("first", (nan, 0)),)),
        OrderReceipt(FP, COST.usd, (SlotReading("first", error="overflow"),)),
        OrderReceipt(FP, COST.usd, (X1, None)),
    ],
)
def test_partial_or_whole_failures_are_charged_unresolved_not_negative(receipt):
    s = session()
    result = s.settle(s.reserve(MQ, mapping=CAL), receipt)
    assert s.ledger.used() == COST and all(r.positive is None for r in result)
    assert not s.freeze() and FP in s.receipts


def test_no_foreign_reference_even_with_calibration_or_raw_one():
    for evidence, mapping in (
        ("any_direct", None),
        ("any_direct", replace(CAL, fingerprint="stale")),
        ("reference_only", CAL),
    ):
        s = session(evidence=evidence)
        result = s.settle(s.reserve(MQ, mapping=mapping), OrderReceipt(FP, 0, (X1,)))
        assert result[0].raw == 1 and not result[0].eligible and not s.freeze()
    s = session("calibration", account="tune")
    with pytest.raises(PermissionError):
        s.reserve(MQ, mapping=CAL)
    s.settle(s.reserve(MQ), OrderReceipt(FP, COST.usd, (X1,)))
    assert s.ledger.used("tune") == COST and not s.freeze()
    audit = session("post_freeze_audit", account="audit")
    with pytest.raises(PermissionError):
        audit.reserve(MQ)
    assert audit.freeze() == ()
    audit.settle(audit.reserve(MQ), OrderReceipt(FP, COST.usd, (X1,)))
    assert audit.ledger.used("audit") == COST and audit.frozen == () and not audit.direct


def test_audit_requires_actual_item_sampling_and_reference_completeness():
    args = {
        "unit": "item",
        "uniform_without_replacement": True,
        "complete_reference": True,
        "frozen": True,
    }
    require_item_audit(**args)
    for key in args:
        with pytest.raises(UnsupportedContract):
            require_item_audit(**(args | {key: "order" if key == "unit" else False}))


def test_no_external_reference_or_rebound_local_identity():
    s = session()
    ref = replace(s.problem.query.reference, tier=MQ.model)
    p = compile_contract(Contract(replace(s.problem.query, reference=ref)))
    with pytest.raises(UnsupportedContract, match="local reference"):
        DecisionSession(p, s.ledger, TARIFF, domain=s.domain)
    prices = Prices(lambda *_: 1)
    a = ActionSpec("k", "S0", "tdec_9b", ("x",), 80, 1, fingerprint="fp")
    s.reference_wave([a], prices, lambda _: [Observation("k", (), error="timeout")])
    assert s.ledger.used() == Resources(1, 0) and not s.local
    for b in (replace(a, key="k2"), replace(a, fingerprint="fp2")):
        with pytest.raises(ValueError, match="fresh"):
            s.reference_wave([replace(b, members=("y",))], prices, None)
    assert s.freeze() == () and s.ledger.used() == Resources(1, 0)


def test_no_mutable_authorization_or_alignment():
    with pytest.raises(ValueError):
        replace(MQ, slots=[X, Y])
    with pytest.raises(ValueError):
        replace(X, question=["mutable"])
    with pytest.raises(ValueError):
        replace(CAL, coefficients=[1.0, 0.0])
