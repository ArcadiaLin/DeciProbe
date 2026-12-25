from dataclasses import replace
from math import log
from types import SimpleNamespace

import pytest

from system.dm.backends.measured import (
    BoundedDM,
    CapturedPath,
    EncodedRequest,
    LocalDM,
    captured_bundle,
)
from system.dm.records import ActionSpec, Candidate, Observation, ReplayBundle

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
    backend = fake_backend(b)
    waves = tuple(
        SimpleNamespace(dispatched=batch, observations=backend.execute(batch))
        for batch in (b.actions[:2], b.actions[2:])
    )
    live = SimpleNamespace(traces=waves, budget_mode=backend.budget_mode)
    cap = captured_bundle(b, live)
    assert cap.actions == b.actions and len(cap.observations) == 3
    assert sum(o.card_seconds for o in cap.observations) == 2.5
    path = CapturedPath(live)
    assert path.budget_mode == "measured_predictive"
    for wave in waves:
        assert path.execute(wave.dispatched) == wave.observations
    with pytest.raises(PermissionError):
        CapturedPath(live).execute(b.actions[:1])


def test_enforced_bound_is_distinct_from_predictive_settlement():
    b = public_bundle()

    def exec_capped(actions, cap):
        assert cap == len(actions)
        return [Observation(a.key, (0.1, 0.9), card_seconds=0.5) for a in actions]

    bounded = BoundedDM(exec_capped, "fixture")
    assert bounded.budget_mode == "measured_bounded"
    assert sum(o.card_seconds for o in bounded.execute(b.actions)) == 1.5
    assert not bounded.breached
    breach = BoundedDM(
        lambda acts, cap: [Observation(acts[0].key, (0.9, 0.1), card_seconds=cap + 0.1)], "fixture"
    )
    assert breach.execute(b.actions[:1])[0].card_seconds == 1.1
    assert breach.breached
    with pytest.raises(RuntimeError, match="breached"):
        breach.execute(b.actions[1:])
