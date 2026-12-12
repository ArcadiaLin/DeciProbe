from dataclasses import replace
from math import log

import pytest

from system.contracts import ActionSpec, Candidate, Observation, QueryContract, ReplayBundle
from system.layer2.backends.measured import (
    BoundedDM,
    CapturedPath,
    EncodedRequest,
    LocalDM,
    captured_bundle,
)
from system.layer3.policies import StaticS0
from system.runner import audit_trace, run

TIER = "tdec_2b"


def public_bundle():
    items = tuple(Candidate(str(i)) for i in range(3))
    actions = tuple(
        ActionSpec(str(i), "S0", TIER, (str(i),), i + 1, 1, fingerprint=f"p{i}") for i in range(3)
    )
    return ReplayBundle(items, actions, (), ((TIER, 1.0),))


def fake_backend(b):
    requests = {
        a.key: EncodedRequest((a.tokens,) * a.tokens, (3, 4), a.fingerprint) for a in b.actions
    }

    def post(port, body):
        assert port == 30001 and body["sampling_params"]["max_new_tokens"] == 1
        assert body["token_ids_logprob"] == [[3, 4]]
        n = len(body["input_ids"][0])
        if n == 2:
            raise TimeoutError()
        return {
            "meta_info": {
                "output_token_ids_logprobs": [[[log(0.05), 3], [log(0.45), 4]]],
                "cached_tokens": 0,
                "prompt_tokens": n,
            }
        }

    return LocalDM(requests, {TIER: 30001}, post=post, clock=iter([2.0, 3.5, 8.0, 9.0]).__next__)


def test_measured_single_card_batch_failure_and_no_duplicate():
    b = public_bundle()
    backend = fake_backend(b)
    obs = backend.execute(b.actions[:2])
    assert obs[0].probabilities == pytest.approx((0.1, 0.9)) and obs[0].label_mass == pytest.approx(
        0.5
    )
    assert obs[1].invalid and obs[1].error == "TimeoutError"
    assert [o.card_seconds for o in obs] == [0.5, 1.0]
    with pytest.raises(PermissionError):
        backend.execute(b.actions[:1])
    with pytest.raises(ValueError):
        backend.execute((replace(b.actions[2], fingerprint="different"),))


def test_measured_cost_survives_capture():
    b = public_bundle()
    q = QueryContract(budget=3, wave_size=2)
    live = run(q, StaticS0(TIER), b, backend=fake_backend(b))
    assert live.cost == 2.5 and live.budget_mode == "measured_predictive"
    assert live.returned == ("0", "2")
    cap = captured_bundle(b, live)
    assert audit_trace(live, cap).actual_settled_total == 2.5
    replay = run(q, StaticS0(TIER), cap, backend=CapturedPath(live))
    assert replay.cost == live.cost and replay.traces == live.traces
    with pytest.raises(PermissionError):
        run(replace(q, wave_size=1), StaticS0(TIER), cap, backend=CapturedPath(live))


def test_enforced_bound_is_distinct_from_predictive_settlement():
    b = public_bundle()

    def exec_capped(actions, cap):
        assert cap == len(actions)
        return [Observation(a.key, (0.1, 0.9), card_seconds=0.5) for a in actions]

    q = QueryContract(budget=2, wave_size=1)
    r = run(q, StaticS0(TIER), b, backend=BoundedDM(exec_capped, "fixture"))
    assert r.cost == 1.5 and r.budget_mode == "measured_bounded"
    with pytest.raises(ValueError):
        run(
            q,
            StaticS0(TIER),
            b,
            backend=BoundedDM(exec_capped, "fixture"),
            curves={(TIER, "S0"): lambda x: 0.1},
        )
    breach = BoundedDM(
        lambda acts, cap: [Observation(acts[0].key, (0.9, 0.1), card_seconds=cap + 0.1)], "fixture"
    )
    r = run(q, StaticS0(TIER), b, backend=breach)
    assert r.cost == 1.1 and r.predicted_feasible is False and len(r.traces) == 1
    assert r.stop_reason == "bound violated"
