"""Failure paths, quota semantics, replay handoff and resource accounting."""

from dataclasses import replace

import pytest

from system.contract.query import Budgets, Pool, QueryContract
from system.dm.records import Observation
from system.reference.examples import REF, backend, binary, choice, coverage, direct, feedback
from system.reference.model import NS, Task
from system.reference.planner import Law, World
from system.reference.programs import Program, fixed
from system.reference.session import Session, verify


def test_expired_foreign_and_tampered_offers_cannot_replace_a_plan():
    session = choice()
    session.advance()
    other = choice()
    other.advance()
    report = session.plan()
    with pytest.raises(ValueError, match="foreign"):
        session.commit(other.plan())
    with pytest.raises(ValueError, match="foreign"):
        session.commit(replace(report, selected=report.options[0].program))
    limited = session.plan(allowance=0)
    assert limited.omitted == 2 and limited.reason == "search_limited"
    with pytest.raises(ValueError, match="stale"):
        session.commit(report)
    session.commit(limited)
    with pytest.raises(ValueError, match="stale"):
        session.commit(limited)
    offer = session.plan()
    frozen = session.finish()
    assert frozen.history.used == ("low:x", "ref:x")
    with pytest.raises(ValueError, match="stale"):
        session.commit(offer)
    with pytest.raises(ValueError, match="frozen"):
        session.advance()
    with pytest.raises(ValueError, match="frozen"):
        session.plan()
    verify(frozen)


def test_pause_transfers_execution_once_and_discards_uncommitted_work():
    original = choice()
    original.advance()
    offer = original.plan()
    paused = original.pause()
    with pytest.raises(ValueError, match="paused"):
        original.advance()
    with pytest.raises(ValueError, match="paused"):
        original.pause()
    resumed = paused.resume()
    with pytest.raises(ValueError, match="used"):
        paused.resume()
    with pytest.raises(ValueError, match="stale"):
        resumed.commit(offer)
    new_offer = resumed.plan()
    assert new_offer == offer
    resumed.commit(new_offer)
    after = resumed.pause().resume().finish()
    assert after.history.used == ("low:x", "ref:y")
    verify(after)


def test_verifier_rejects_edited_history_and_edited_decisions():
    session = feedback()
    session.advance()
    report = session.plan()
    session.commit(report)
    frozen = session.finish()
    h = frozen.history
    first, second = h.receipts
    with pytest.raises(ValueError, match="checkpoint"):
        verify(replace(frozen, history=replace(h, receipts=(replace(first, charged_ns=0), second))))
    with pytest.raises(ValueError, match="decision"):
        verify(replace(frozen, decisions=((None, replace(report, selected=report.protected)),)))
    with pytest.raises(ValueError, match="dispatch"):
        verify(replace(frozen, history=replace(h, receipts=(second, first))))


def test_identical_keys_do_not_hide_a_change_to_early_stopping():
    setup = choice().snapshot()
    task = replace(setup.task, actions=setup.task.actions[:2], domain=("x",))
    law = Law("x", tuple(World(w.mass, w.responses[:2]) for w in setup.laws[0].worlds))
    base = replace(setup.baseline, stop_when_full=True)
    session = Session(task, backend(task, law.worlds[0].responses), base, (law,))
    assert session.advance().returned == ("x",)
    offer = session.plan()
    assert offer.options[0].order.stop == "quota_filled"
    assert offer.selected == Program("ref:x", ("ref:x",))
    session.commit(offer)
    assert session.finish().returned == ()


def test_paid_invalid_upgrade_preserves_existing_evidence():
    s = choice().snapshot()
    target = (binary("low:x", 0.7), Observation("ref:x", (), invalid=True), binary("ref:y", 0))
    result = Session(s.task, backend(s.task, target), s.baseline).finish()
    assert result.history.receipts[-1].branch == "invalid"
    assert result.history.spent == 3 * NS and result.returned == ("x",)
    assert result.history.evidence(s.task)["x"][0] != REF.tier


def test_group_verification_survives_pause_and_search_interruption():
    session = coverage(opened=True)
    session.commit(session.plan())
    state = session.advance()
    assert state.history.pending == ("ref:x", "ref:y") and not state.returned
    assert state.history.receipts[0].reserved_ns == 10 * NS
    session = session.pause().resume()
    report = session.plan(allowance=0)
    assert report.reason == "committed_completion" and len(report.options) == 1
    session.commit(report)
    result = session.pause().resume().finish()
    assert [r.reserved_ns for r in result.history.receipts] == [10 * NS, 8 * NS, 4 * NS]
    assert result.history.spent == 10 * NS and result.returned == ("x",)
    verify(result)


def test_invalid_group_expands_and_failed_confirmation_is_unfulfilled():
    s = coverage().snapshot()
    target = (
        Observation("ref:x", (), invalid=True),
        binary("ref:y", 1),
        Observation("s1:xy", (), overflow=True),
    )
    session = Session(s.task, backend(s.task, target), s.baseline, s.laws)
    session.commit(session.plan())
    frozen = session.finish()
    h = frozen.history
    assert h.stop == "unfulfilled" and h.unfulfilled == ("ref:x",)
    assert h.spent == 10 * NS
    assert h.receipts[0].branch == "invalid_expand" and not h.closed
    assert frozen.returned == ("y",)
    verify(frozen)


def test_witness_only_creates_a_same_tier_verification():
    s = coverage().snapshot()
    a, b, group = s.task.actions
    witness = replace(group, kind="S2", key="s2:xy", fingerprint="synthetic-s2-v1/xy")
    task = replace(s.task, actions=(a, b, witness))
    response = Observation(witness.key, (0.01, 0.97, 0.01, 0.01))
    positive = (binary(a.key, 1), binary(b.key, 0), response)
    law = Law("unique", (World(1, positive),))
    for bit in (0, 1):
        target = (binary(a.key, bit), *positive[1:])
        session = Session(task, backend(task, target), fixed(task), (law,))
        report = session.plan()
        assert report.selected.keys == ("s2:xy",)
        session.commit(report)
        prefix = session.advance()
        assert not prefix.returned
        assert prefix.history.pending == (a.key,) and prefix.history.closed == {"y"}
        frozen = session.finish()
        assert frozen.history.used == (witness.key, a.key)
        assert frozen.history.spent == 6 * NS
        assert frozen.returned == (("x",) if bit else ())


def test_charge_rounds_up_cap_rounds_down_and_pools_bind():
    b = Budgets(exec=1, pools=(Pool("total", ("exec", "tune"), 0.0000000039),))
    task = Task(
        QueryContract(budgets=b, reference=REF),
        ("x", "y"),
        (direct("x", 0.0000000011), direct("y", 0.0000000011)),
    )
    target = (binary("ref:x", 1), binary("ref:y", 1))
    replay = backend(task, target)
    session = Session(task, replay, fixed(task))
    h = session.finish().history
    assert task.cap == 3 and h.spent == 2 and h.stop == "no_affordable_action"
    with pytest.raises(PermissionError, match="undispatched"):
        replay.read("ref:y")


def test_overcharge_is_retained_and_execution_stops():
    s = coverage(budget=8).snapshot()
    target = (replace(binary("ref:x", 1), card_seconds=9), binary("ref:y", 0), binary("s1:xy", 1))
    result = Session(s.task, backend(s.task, target), s.baseline).finish()
    assert result.history.stop == "tariff_breach"
    assert result.history.spent == 9 * NS > s.task.cap
    assert result.history.used == ("ref:x",)
    verify(result)


def test_reject_unavailable_capabilities_and_incomplete_menus():
    s = coverage().snapshot()
    task = s.task
    x, y, group = task.actions
    with pytest.raises(ValueError, match="verification"):
        replace(task, actions=(x, group))
    with pytest.raises(ValueError, match="in-context"):
        replace(task, actions=(x, y, replace(group, tokens=32768)))
    with pytest.raises(ValueError, match="partition"):
        replace(task, actions=(x, y, replace(group, bucket="paid")))
    with pytest.raises(ValueError, match="duplicate"):
        replace(task, actions=(x, y, replace(group, fingerprint=x.fingerprint)))
    with pytest.raises(ValueError, match="B_exec"):
        replace(task, query=replace(task.query, budgets=Budgets(exec=10, audit=1)))
    with pytest.raises(ValueError, match="reference eligibility"):
        replace(task, reference_only=False)
    with pytest.raises(ValueError, match="affordable"):
        coverage(budget=7)
    with pytest.raises(ValueError, match="automatic"):
        Program("double bill", (group.key, x.key)).validate(task, s.history)
