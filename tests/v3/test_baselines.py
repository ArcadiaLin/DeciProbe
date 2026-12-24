"""Differential checks against the existing V2 controller on the common replay subset."""

from dataclasses import replace

import pytest

from system.layer2.backends.replay import ReplayBackend
from system.v2.audit import audit_result
from system.v2.config import static_pointwise
from system.v2.controller import Engine
from system.v2.policies import BandCascadePolicy, FixedTierPolicy
from system.v3.model import NS, Task
from system.v3.programs import cascade, fixed
from system.v3.session import Session, verify
from tests.v2.v2_synth import LO, REF, akey, contract, make_bundle, make_catalog


@pytest.mark.parametrize("kind", ["fixed", "band"])
@pytest.mark.parametrize("limit,cap", [(None, 128), (2, 128), (1, 22), (0, 128), (None, 0)])
@pytest.mark.parametrize("failed", [False, True])
def test_v2_parity_across_every_pause(kind, limit, cap, failed):
    scores = (0.44, 0.18, 0.27, 0.85, 0.39, 0.57, 0.21, 0.72)
    original, _ = make_bundle(
        n=len(scores),
        seed=42,
        feature=False,
        q_override={(LO, f"c{i:03d}"): p for i, p in enumerate(scores)},
    )
    actions = tuple(a for a in original.actions if a.tier in (LO, REF))
    keys = {a.key for a in actions}
    failures = {akey(REF, "S0", 0, "c004"), akey(LO, "S0", 0, "c000")} if failed else set()
    observations = tuple(
        replace(o, invalid=True, probabilities=()) if o.key in failures else o
        for o in original.observations
        if o.key in keys
    )
    bundle = replace(original, actions=actions, observations=observations)
    query = contract(exec=cap, limit=limit)
    task = Task(query, tuple(c.candidate_id for c in bundle.candidates), actions)
    band = (0.2, 0.7)
    if kind == "fixed":
        policy = FixedTierPolicy(REF, order="input", w=1)
        mechanisms, params = static_pointwise(REF, w=1)
        program = fixed(task)
    else:
        policy = BandCascadePolicy(LO, REF, band, order="input", w=1)
        mechanisms, params = static_pointwise(LO, w=1)
        mechanisms = replace(mechanisms, tiers=(LO, REF), upgrades=True)
        program = cascade(task, LO, band)
    result = Engine(
        query,
        make_catalog(),
        replace(bundle, observations=()),
        ReplayBackend(bundle),
        policy=policy,
        mechanisms=mechanisms,
        params=params,
    ).run()
    audit = audit_result(result.to_json(), bundle)
    assert audit.ok, audit.failures
    full = Session(task, ReplayBackend(bundle), program).finish()
    verify(full)
    assert full.returned == result.returned
    assert full.history.stop == result.stop_reason
    assert full.history.spent == result.exec_cost * NS
    assert not full.history.pending and not full.history.unfulfilled and not result.unfulfilled

    backend = ReplayBackend(bundle)
    session = Session(task, backend, program)
    returned = set()
    for wave in result.waves:
        if "results" not in wave:
            continue
        (actual,) = wave["results"]
        state = session.advance()
        receipt = state.history.receipts[-1]
        assert receipt.observation == backend.read(actual["key"])
        assert receipt.charged_ns == actual["charge"] * NS
        assert receipt.reserved_ns == wave["ledger_reserved"]["exec"]["new"] * NS
        assert (receipt.branch == "direct") == actual["valid"]
        assert state.history.spent == wave["ledger"]["exec"]["settled"] * NS
        returned.update(wave["returned_added"])
        returned.difference_update(wave["returned_removed"])
        assert set(state.returned) == returned
        session = session.pause().resume()
    assert session.finish() == full
    assert session.pause().resume().finish() == full
