"""CPU only. Includes tie cases, missing support, prohibited information and identities."""

import math
from itertools import product

import numpy as np
import pytest
from anchors import anchor_ids
from frames import CELLS, PROGS, Frame, frame, id_hash
from freeze_outputs import decode, freeze
from no9 import choose
from scipy.special import expit
from scoring import bounds, compare, fixed_values, nested, routed
from select_cal import select
from signals import admit, clipped, decisions, fit, learn, map_one, raw_table


def fake():
    n = 7
    orders = {"one": np.asarray([4, 3, 6, 2, 1, 0, 5]), "two": np.asarray([5, 3, 2, 0, 1, 6, 4])}
    rows = []
    for cell, (penalty, _) in CELLS.items():
        for program in PROGS:
            for s in range(5):
                q = "one" if (s + int(program.startswith("random"))) % 2 == 0 else "two"
                take = 3 + (s % 3)
                rows.append(
                    {
                        "queue": q,
                        "cell": cell,
                        "program": program,
                        "tier": int(program[-1]),
                        "count": take,
                        "fp": penalty,
                        "k": 2 if cell.startswith("limit") else None,
                        "paid": id_hash(orders[q][:take]),
                        "cost_ns": 100 + s,
                        "cap_ns": 120,
                    }
                )
    return Frame("tiny", "test", "s", n, rows, np.arange(n), np.arange(n), orders)


def test_logit_mle():
    x = np.arange(-5.0, 6.0)
    w, err = fit(x, expit(x), True)
    assert np.allclose(w, [1, 0]) and err < 1e-8
    w, _ = fit(x, expit(-10 * x), True)
    assert w[0] == 0
    for y in (np.zeros_like(x), np.ones_like(x)):
        coef, err = fit(x, y, True)
        assert math.isfinite(sum(coef)) and err < 1e-7


def test_exact_k_and_ties():
    paid = np.array([8, 1, 0, 6])
    raw = np.array([0.9, 0.5, 0.1, 0.9])
    assert admit({"kind": "cat"}, 3, paid, raw, 5, 1).tolist() == [1]
    assert admit({"kind": "rank"}, 3, paid, raw, 5, 1).tolist() == [6]
    assert admit({"kind": "rank"}, 3, paid, raw, 5, None).tolist() == [6, 8, 1]
    assert admit({"kind": "fit", "ab": [[10.0, 100.0]]}, 0, paid, raw, 1, 2).tolist() == [6, 8]
    assert admit({"kind": "fit", "ab": [[0.0, -2.0]]}, 0, paid, raw, 1, 2).tolist() == []
    with pytest.raises(ValueError):
        admit({"kind": "raw"}, 0, paid[:-1], raw, 5, None)


def test_decisions_use_paid_only():
    f = fake()
    f.rows = f.rows[:1]
    r = f.rows[0]
    x = np.zeros((4, f.n)) + 0.7
    head = {"kind": "fit", "ab": [[1.0, 0.0]] * 4}
    before = decisions(f, x, head)
    x[:, :] = np.nan
    x[r["tier"], f.paid(r)] = 0.7
    after = decisions(f, x, head)
    assert np.array_equal(before[0], after[0]) and len(before[0]) == r["count"]
    r["paid"] = "stale"
    with pytest.raises(ValueError):
        decisions(f, x, head)


def test_rank_frozen_packet_roundtrip():
    f = fake()
    raw = np.linspace(0, 1, 4 * f.n).reshape(4, -1)
    maps = {"a": {"kind": "raw"}, "b": {"kind": "fit", "ab": [[1.0, -3.0]] * 4}}
    out = decode(f, freeze(f, {"calibration": maps, "task": f.task}, raw))
    for m, h in maps.items():
        for a, b in zip(decisions(f, raw, h), out[m], strict=True):
            assert np.array_equal(a, b)


def test_bounds_vs_exhaustive():
    f = fake()
    raw = np.tile([0.0, 0.1, 0.2, 0.2, 0.2, 0.99999999, 1.0], (4, 1))
    groups = nested(f)
    tiny = {k: v for k, v in groups.items() if k[-1] == "random-0"}
    for bits in product((0, 1), repeat=f.n):
        y = np.array(bits)
        exact = bounds(f, raw, y, tiny)
        for (cell, p), inds in tiny.items():
            start = f.rows[inds[0]]
            k = start["k"]
            best = 0
            for style in (raw[0], np.round(clipped(raw[0]), 9), np.zeros(f.n)):
                for cut in sorted(set(style)):
                    val = 0
                    for i in inds:
                        valid = [j for j in f.paid(f.rows[i]) if style[j] >= cut]
                        chosen = sorted(valid, key=lambda j: (-style[j], j))[:k]
                        val += sum(2 if bits[j] else -start["fp"] for j in chosen)
                    best = max(best, val)
            expected = (best / len(inds) - min(sum(bits), k or f.n)) * (1 if k else 1000 / f.n)
            assert abs(exact[cell, p] - expected) < 1e-8


def test_monotone_cannot_reorder():
    scores = np.linspace(0.01, 0.99, 50)
    ids = np.arange(50)
    for a in (0.03, 0.5, 1.0, 10.0, 100.0):
        for b in (-3.0, 0.0, 3.0):
            selected = admit({"kind": "fit", "ab": [[a, b]]}, 0, ids, scores, 5, 10)
            assert np.array_equal(selected, ids[::-1][: len(selected)])


def test_cross_tier_isolation_real():
    f = frame("amazon_google", "cal")
    raw = raw_table(f)
    idx = anchor_ids(f)
    g = raw[[3, 3]][:, idx].copy()
    heads, _, _ = learn(f, raw, g, idx)
    a = choose(f, raw[:3], idx, g[0], heads["G1S.256"])
    raw[3] = 1 - raw[3]
    changed, _, _ = learn(f, raw, g, idx)
    assert heads["G1S.256"]["ab"][:3] == changed["G1S.256"]["ab"][:3]
    b = choose(f, raw[:3], idx, g[0], changed["G1S.256"])
    assert a == b and all(
        not r["choice"].endswith("3") for v in b["selected"].values() for r in v.values()
    )


def test_clones_and_decomposition_real_inputs_synthetic_outcomes():
    task = "movie_opposite"
    f = frame(task, "cal")
    raw = raw_table(f)
    idx = anchor_ids(f)
    policy = select(f, raw, raw[[3, 3]][:, idx], idx)
    test = frame(task, "test")
    local = raw_table(test)
    out = decode(test, freeze(test, policy, local))
    y = (np.arange(test.n) % 5 == 0).astype(np.int64)
    fixed, _ = fixed_values(test, policy, local, (y, local[3] >= 0.5), out)
    route = routed(test, policy, fixed)
    for r in compare(test, policy, fixed, route):
        if r["target"].startswith("G") and r["track"] == "matched":
            assert r["delta"] == 0 and r["switch"] == 0
        assert np.isclose(r["delta"], r["reference"] + r["fixed"] + r["replan"])
        assert np.isclose(r["delta"], r["representable"] + r["selection"])
    assert np.array_equal(map_one({"kind": "cat"}, 3, local[3])[0], local[3] >= 0.5)
