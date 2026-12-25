"""CPU-only microchecks. Run from repository root with PYTHONPATH=. and the root venv."""

import csv
import gzip
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow as pa

from system.layer3.certification import count_interval
from system.v2.api import make_policy
from system.v2.audit import audit_result
from system.v2.batching import BatchParams
from system.v2.calibration import map_fit
from system.v2.certify import regret_bound
from system.v2.config import Mechanisms, Params, static_pointwise
from system.v2.frontier import PlanPoint, allocate, upper_hull
from system.v2.optimizer import OptimizerPolicy
from system.v2.policies import BandCascadePolicy, FixedTierPolicy
from system.v2.utility import logit, sigmoid
from tests.v2.test_v2_engine import run
from tests.v2.test_v2_online_calibration import paired_run
from tests.v2.v2_synth import LO, MID, REF, contract, make_bundle, make_catalog


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history():
    root = Path("runs/main4/replay-a-v2")
    key = "U_bal/primary_wave_surface/enron_entity/b0.3_k10"
    cell = json.loads((root / "analysis/U_bal/enron_entity-b0.3_k10.json").read_text())
    choice = json.loads((root / "selection-U_bal.json").read_text())["choices"][key]
    assert choice == cell["selection"] and choice["candidate_pool"] == "lexical_0p8b"
    print("Main4", key, cell["identity"], choice)
    docs = []
    for arm in (choice["candidate_pool"], "main_optimizer"):
        agg = cell["arms"][arm]
        print(arm, "5-seed mean", agg["reference"], agg["gold"], agg["mean_ledger"])
        path = root / "test" / key / arm / "20261211.trace"
        row = json.loads(path.with_suffix(".json").read_text())
        assert row["trace_sha256"] == checksum(path) and row["audit"]["ok"]
        assert row["identity"] == cell["identity"]
        raw = path.read_bytes()
        packed = json.loads(
            pa.Codec("zstd").decompress(raw[8:], int.from_bytes(raw[:8], "big"), asbytes=True)
        )
        d = packed["doc"]
        docs.append(d)
        prov = d["provenance"]
        print(
            path,
            row["trace_sha256"],
            {k: prov[k] for k in ("git_commit", "git_dirty", "snapshot", "cost_model", "seed")},
        )
        print(
            d["config"]["contract"],
            row["metrics"]["realized_utility"],
            d["stop_reason"],
            d["by_purpose"],
            d["stats"]["map_fits"],
        )
        print(
            "first wave",
            d["waves"][0]["requests"],
            "first action indices",
            packed["requests"]["key"][:4],
            d["waves"][0]["policy"],
        )
    base, opt = docs
    assert base["config"]["contract"] == opt["config"]["contract"]
    for k in ("snapshot", "cost_model", "seed", "catalog_version"):
        assert base["provenance"][k] == opt["provenance"][k]
    print(
        "base returns in optimizer",
        Counter(
            (opt["decisions"]["bucket"][i], opt["decisions"]["status"][i]) for i in base["returned"]
        ),
    )
    print("first execution", opt["waves"][1]["policy"]["buckets"])
    # Read a few historical development traces only, never the snapshot.
    smoke = Path("runs/v2-smoke/20261220T042500")
    print(smoke, (smoke / "manifest.json").read_text())
    with (smoke / "results.csv").open() as f:
        rows = {
            r["variant"]: r
            for r in csv.DictReader(f)
            if r["task"] == "enron_entity" and r["budget_mult"] == "0.3" and r["limit"] == "20"
        }
    traces = {}
    for v in ("optimizer", "fixed_lexical_0p8b", "fixed_0p8b", "band_cascade", "probe_then_freeze"):
        row = rows[v]
        path = smoke / "traces" / (row["cell"] + ".json.gz")
        with gzip.open(path) as f:
            d = json.load(f)
        traces[v] = d
        assert d["config"]["contract"] == traces["optimizer"]["config"]["contract"]
        assert row["audit_ok"] == "True" and not d["overruns"] and not d["unfulfilled"]
        direct = {
            r["members"][0] for w in d["waves"] for r in w.get("requests", []) if r["kind"] == "S0"
        }
        print(
            v,
            checksum(path),
            len(direct),
            len(d["returned"]),
            row["u_ref"],
            row["u_gold"],
            d["stop_reason"],
            d["by_purpose"],
        )
        if v not in ("optimizer", "fixed_lexical_0p8b"):
            continue
        for w in d["waves"]:
            policy = w["policy"]
            rr = w.get("requests", [])
            print(
                w["wave"],
                w.get("phase"),
                "first",
                rr[0]["members"] if rr else None,
                Counter((r["purpose"], r["tier"]) for r in rr),
                w.get("actual_cost"),
                w.get("returned_size"),
                "lambda",
                policy.get("lambda", policy.get("lambda0")),
                policy.get("buckets"),
                w.get("calibration"),
            )
    a, b = traces["optimizer"], traces["fixed_lexical_0p8b"]
    counts = Counter(
        (a["decisions"][i]["bucket"], a["decisions"][i]["status"]) for i in b["returned"]
    )
    print(counts)
    assert counts == {("b3", "unjudged"): 20}
    p = a["waves"][0]["policy"]
    for t in p["init_tier_candidates"]:
        assert math.isclose(t["G"] - p["lambda0"] * t["C"], t["net"])
    print(p)
    w = a["waves"][1]
    print(w["scheme_selection"])
    p = w["policy"]
    f = p["frontier"]["b1"]
    slope = (f[4][1] - f[3][1]) / (f[4][2] - f[3][2])
    print("b1", f, "slope", slope, "lambda", p["lambda"], "allocation", p["alloc"])
    assert abs(slope - p["lambda"]) < 5e-6
    for bkt in p["buckets"].values():
        assert math.isclose(bkt["net"], bkt["G"] - p["lambda"] * bkt["C"])


def baseline():
    b, _ = make_bundle(24, seed=3)
    cat = make_catalog()
    q = contract(exec=18, limit=3)
    for name in ("fixed_lexical", "fixed_tier", "band_cascade", "interleaved_cascade"):
        fixed = name.startswith("fixed")
        args = (
            {"tier": LO, "w": 4} if fixed else {"low": LO, "high": REF, "band": (0.2, 0.8), "w": 4}
        )
        query = q if fixed else contract(exec=42, limit=3)
        policy, m, p = make_policy(name, args, cat, query, Mechanisms(), Params())
        order = "lexical" if name == "fixed_lexical" else "random"
        manual = (
            FixedTierPolicy(LO, order=order, w=4)
            if fixed
            else BandCascadePolicy(
                LO, REF, (0.2, 0.8), interleave=name == "interleaved_cascade", w=4
            )
        )
        e, a = run(b, cat, query, policy=policy, mech=m, params=p)
        _, c = run(b, cat, query, policy=manual, mech=m, params=p)

        def signature(r):
            return (
                [
                    [(t["key"], t["purpose"], t["predicted"]) for t in w.get("requests", [])]
                    for w in r.waves
                ],
                r.ledger,
                r.by_purpose,
                r.decisions,
                r.returned,
                r.stop_reason,
            )

        assert signature(a) == signature(c)
        assert audit_result(a.to_json(), b).ok
        ids = [r["members"][0] for w in a.waves for r in w.get("requests", []) if r["tier"] == LO]
        if fixed:
            rank = list(e.perm)
            if order == "lexical":
                rank.sort(key=lambda i: -e.proxy_values("bm25")[i])
            assert ids == rank[: len(ids)]
        print(name, ids, a.by_purpose, a.returned, a.stop_reason)
    m, p = static_pointwise(LO, w=4)
    _, o = run(b, cat, q, mech=m, params=p)
    print("static_pointwise with OptimizerPolicy", o.by_purpose, o.stop_reason, o.returned)

    # Flip every hidden score while holding visible features and costs fixed.
    def replay(bundle):
        _, r = run(
            bundle,
            cat,
            contract(exec=160, limit=2),
            mech=Mechanisms(groups=(), exploration=False, tiers=(REF,)),
            params=Params(batch=BatchParams(adaptive=False, fixed=4)),
        )
        return r

    b = replace(
        b, observations=tuple(replace(o, probabilities=(0.999, 0.001)) for o in b.observations)
    )
    changed = replace(
        b,
        observations=tuple(replace(o, probabilities=o.probabilities[::-1]) for o in b.observations),
    )
    a, c = map(replay, (b, changed))
    assert a.waves[0]["requests"] == c.waves[0]["requests"]
    assert a.waves[0]["results"] != c.waves[0]["results"]
    for i, r in enumerate((a, c)):
        for w in r.waves:
            print(
                "paired histories",
                i,
                w["wave"],
                w.get("phase"),
                [rq["key"] for rq in w.get("requests", [])],
                w.get("actual_cost"),
                w["policy"].get("pi0"),
                w["policy"].get("buckets"),
                w.get("returned_size"),
                w.get("stop"),
            )
    assert any(u.get("requests") != v.get("requests") for u, v in zip(a.waves, c.waves)) or len(
        a.waves
    ) != len(c.waves)


def boundaries():
    # Compare the closed form with complete signal/truth branches, K=1.
    for n, h, f in ((3, Q(3, 4), Q(1, 4)), (2, Q(7, 8), Q(1, 8))):
        pi = Q(2, 5)
        r = pi * h + (1 - pi) * f
        value = cost = 0
        for path in product(tuple(product((0, 1), repeat=2)), repeat=n):
            mass = Q(1)
            for y, z in path:
                rate = h if y else f
                mass *= (pi if y else 1 - pi) * (rate if z else 1 - rate)
            first = next((i for i, (_, z) in enumerate(path) if z), n)
            cost += mass * min(first + 1, n)
            if first < n:
                value += mass * (3 * path[first][0] - 1)
        assert value == (3 * pi * h / r - 1) * (1 - (1 - r) ** n)
        assert cost == sum((1 - r) ** i for i in range(n))
        print("T1 fixed prefix n, gain, expected calls", n, value, cost)
    for size in (2, 4, 10):
        for j in range(size + 1):
            saved = 1 if j == 0 else (1 - Q(1, size) if j == 1 else 0)
            assert max(0, 1 - Q(j, 2)) <= saved <= 1 - Q(j, size)
    for law in ({0: Q(9, 10), 10: Q(1, 10)}, {1: Q(1)}, {0: Q(1, 2), 2: Q(1, 2)}):
        assert sum(w * j for j, w in law.items()) == 1
        s1 = Q(13, 10) - law.get(0, 0)
        s2 = s1 - Q(9, 10) * law.get(1, 0)
        assert Q(2, 5) <= s2 <= Q(4, 5)
        print("T2 equal marginals .1, rho .3", law, "S1", s1, "S2", s2)
    for gaps in ((-2, 3), (0, 3), (-2, -1)):
        gain = sum(max(0, d) for d in gaps) * Q(1, 2) - max(0, sum(gaps) * Q(1, 2))
        assert gain == min(sum(max(0, s * d) for d in gaps) * Q(1, 2) for s in (-1, 1))
        print("T5 conditional differences, signal value", gaps, gain)


def waves():
    cases = list(product((0, 1), repeat=2))

    # T5/T7. Same state for both x, independent y. No within-wave lookahead.
    def value(policy):
        v = 0
        for x, y in cases:
            w = Q(1, 2) * (Q(3, 4) if y else Q(1, 4))
            v += w * policy(x, y)
        return v

    static = max(value(lambda x, y: x + y), value(lambda x, y: 2 * x))
    split = value(lambda x, y: x + (x if x else y))
    assert (static, split) == (Q(5, 4), Q(11, 8))
    print(
        "T5 static, wave, item (cost, TP)",
        (2, static),
        (2, split),
        (2, split),
        "mandatory split fee=1, one direct+fee",
        (2, Q(3, 4)),
    )
    # Ordinary execution anchors entering the actual Engine, no purchases.
    for flag in (False, True):
        _, res = paired_run([0.1, 0.2, 0.8, 0.9, 0.3], mech=Mechanisms(calibration=flag))
        assert ("c004" in res.returned) == flag
        print(
            "T6 paired",
            flag,
            res.decisions["c004"],
            res.by_purpose,
            [w.get("calibration") for w in res.waves],
        )
    assert Q(1, 5) ** 2 > Q(1, 10) ** 2  # Brier loss for y=1, .8 -> .9
    for budget in (2, 3, 4):
        plain = Q(min(2, budget // 2), 2)
        buy = Q(3, 4) if budget >= 3 else None
        print(
            "T6 symmetric sign",
            budget,
            "direct",
            plain,
            "signal+confirm",
            buy,
            "net U",
            2 * (buy - plain) if buy else "cannot confirm",
        )
    # T7 restricted controller. Z is a paid exact reference for a different row,
    # a noisy signal of the common state. The scheduler never sees hidden theta.
    for accuracy in (Q(3, 4), Q(1, 2)):
        js = {}
        for wave, online in cases:
            expected = 0
            for z in (0, 1):
                da, db = (
                    map_fit(np.array([0.0]), np.array([z]), np.zeros(2), 0.25 * np.eye(2)).theta
                    if online
                    else (0.0, 0.0)
                )
                score = sigmoid((1 + da) * logit(0.32) + db)
                pick = "x" if wave and sigmoid(db) > 0.52 else "y"
                accept = score >= 1 / 3
                term = 0
                for theta, y in cases:
                    prob = (accuracy if theta == z else 1 - accuracy) * (
                        Q(13, 25) if y else Q(12, 25)
                    )
                    yes = theta if pick == "x" else y
                    term += prob * (2 * (z + yes) + accept * (3 * theta - 1) - (z + 2 * theta + y))
                expected += term / 2
                print(
                    "T7",
                    accuracy,
                    wave,
                    online,
                    "paid Z",
                    z,
                    "theta_MAP",
                    da,
                    db,
                    "u",
                    score,
                    accept,
                    "next",
                    pick,
                    "conditional U",
                    term,
                )
            js[wave, online] = expected
        a, b, c, d = (js[k] for k in cases)
        no_anchor = sum(
            Q(1, 2)
            * (accuracy if theta == z else 1 - accuracy)
            * (Q(13, 25) if y else Q(12, 25))
            * (2 * (theta + y) + 3 * z - 1 - (2 * theta + y + z))
            for theta, z, y in product((0, 1), repeat=3)
        )
        assert no_anchor == Q(13, 25)
        print(
            "J00/01/10/11",
            a,
            b,
            c,
            d,
            "dMAP",
            d - c,
            "dwave",
            d - b,
            "interaction",
            d - c - b + a,
            "optional vs no-anchor",
            no_anchor,
            [max(j, no_anchor) for j in (a, b, c, d)],
        )
        assert (
            a == c == Q(1, 50) and b - a == (3 * accuracy - 1) / 2 and d - b == accuracy - Q(13, 25)
        )
        assert (d > no_anchor) == (accuracy == Q(3, 4))


def pricing():
    pts = [PlanPoint("u", "mid", 3, 2), PlanPoint("u", "high", 5, 3)]
    for raw in [pts, pts[:1]]:
        hull = upper_hull(raw, "u")
        sol = allocate({"u": hull}, 2)
        print(
            "T8",
            [(p.C, p.G) for p in hull],
            sol,
            OptimizerPolicy()._choices({"u": hull}, sol)["u"].name,
        )
        assert math.isclose(sol.value, 10 / 3 if len(raw) == 2 else 3)
    assert max(p.G for p in pts if p.C <= 2) == 3
    b, truth = make_bundle(6, seed=3, pos_rate=0.5)
    # The exact comparator knows only the frozen estimator and the price list.
    direct = {LO: Q(29, 32), MID: Q(753, 800)}
    exact = max(
        (i * direct[LO] + j * direct[MID], i, j)
        for i in range(7)
        for j in range(7 - i)
        if i + 3 * j <= 8
    )
    print("T8 exact on estimated gains", exact)
    for mix in (False, True, None):
        m = Mechanisms(
            exploration=False,
            partition=False,
            direction=False,
            groups=(),
            upgrades=False,
            calibration=False,
            tiers=(LO, MID),
            fractional_dispatch=bool(mix),
        )
        p = Params(
            max_waves=1,
            scan_lookahead=6,
            coverage_levels=(1.0,),
            batch=BatchParams(adaptive=False, fixed=6),
            tail_guard=False,
        )
        fixed = FixedTierPolicy(LO, w=6) if mix is None else None
        _, r = run(b, make_catalog(pi=0.5), contract(exec=8), mech=m, params=p, policy=fixed)
        w = r.waves[0]
        req = w["requests"]
        value = sum(direct[t["tier"]] for t in req)
        u = sum(3 * truth[i] - 1 for i in r.returned) - sum(truth.values())
        print(
            "T8 mix",
            mix,
            w["policy"],
            "dispatched",
            Counter(t["tier"] for t in req),
            "pred",
            value,
            w["predicted_cost"],
            "paid",
            r.exec_cost,
            "U",
            u,
            r.stop_reason,
        )
        assert audit_result(r.to_json(), b).ok and r.exec_cost <= 8
        if mix is not None:
            assert math.isclose(w["policy"]["alloc"]["value"], float(exact[0]))
            assert all(math.isclose(t["gain"], float(direct[t["tier"]])) for t in req)
            assert (value == exact[0]) == mix
    # Monotone upper bound with zero observed mistakes. Check the optimistic
    # sample requirement for a single fixed checkpoint, using the code's risk.
    risk = 6 * 0.05 / math.pi**2
    for fp_limit in (0, 1):
        pop = 10
        n = min(n for n in range(1, pop + 1) if count_interval(pop, n, 0, 2 * risk)[1] <= fp_limit)
        exact_n = min(
            n
            for n in range(1, pop + 1)
            if math.comb(pop - fp_limit - 1, n) / math.comb(pop, n) < risk
        )
        assert n == exact_n
        print(
            "audit: K=10, R=10, first checkpoint, allowed FP",
            fp_limit,
            "epsilon",
            regret_bound(2, 1, 10, 10, fp_limit),
            "best n",
            n,
        )


if __name__ == "__main__":
    start = time.perf_counter()
    print(
        sys.version,
        np.__version__,
        pa.__version__,
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True),
    )
    for file in sorted(
        [
            *Path("system/v2").glob("*.py"),
            *Path("tmps/appendix").glob("*"),
            Path(__file__),
            Path("tests/v2/v2_synth.py"),
            Path("experiments/main4/configs/arms.yaml"),
        ]
    ):
        print(file, checksum(file))
    for check in (baseline, boundaries, waves, pricing, history):
        check()
        print(
            "PASS",
            check.__name__,
            "cumulative time",
            time.perf_counter() - start,
            "peak KiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
