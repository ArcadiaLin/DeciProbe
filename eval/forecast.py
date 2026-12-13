"""Compress independent calibration readouts into anonymous conditional scenarios."""

from collections import defaultdict
from hashlib import sha256
from random import Random

from system.catalog import Catalog
from system.layer1.partitions import SinglePartition
from system.layer2.structures import S4_Score1D
from system.layer3.calibration import FrozenPlatt
from system.layer3.forecast import EmpiricalForecast


def fit_forecast(
    training,
    *,
    partitioner=None,
    samples=64,
    seed=20261212,
    reference="tdec_9b",
    independent=False,
    prior_strength=16,
):
    """Use cal only. Custom data require explicit confirmation of split independence.

    Rows preserve joint gate and pointwise scores and contain no labels or item IDs.
    The signal model is calibrated posterior resampling, not a ground truth oracle.
    """
    if samples < 1:
        raise ValueError("empty scenario pool")
    pools = defaultdict(list)
    origins = []
    for b in training:
        meta = dict(b.provenance)
        if meta.get("split") != "cal" and (not independent or "split" in meta):
            raise ValueError("forecast needs separate calibration observations")
        origins.append(
            sha256(
                repr((b.provenance, b.calibration, b.actions, b.observations)).encode()
            ).hexdigest()
        )
        cat = Catalog(b.actions, calibration=b.calibration, bucket_specs=b.bucket_specs)
        candidates = {c.candidate_id: c for c in b.candidates}
        parts = (partitioner or SinglePartition()).partition(
            b.candidates, {i: dict(c.features) for i, c in candidates.items()}, cat
        )
        buckets = {i: name for name, ids in parts.items() for i in ids}
        obs = {o.key: o for o in b.observations}
        est = FrozenPlatt()

        def add(tier, kind, size, ids, row, buckets=buckets):
            keys = {buckets[i] for i in ids}
            for bucket in ["*", next(iter(keys))] if len(keys) == 1 else ["*"]:
                pools[tier, kind, size, bucket].append(row)

        points = {}
        for (tier, i), a in cat.point.items():
            o = obs[a.key]
            if not o.invalid:
                p = est.estimate(o.probabilities[1], a, cat)
                points[tier, i] = p
                add(tier, "S0", 1, (i,), ((), (p,)))
        for a in b.actions:
            if (
                a.kind not in ("S1", "S2")
                or len(a.members) <= 1
                or not all((a.tier, i) in points for i in a.members)
            ):
                continue
            o = obs[a.key]
            scores = (
                ()
                if o.invalid or not o.probabilities
                else (
                    (est.estimate(o.probabilities[1], a, cat),)
                    if a.kind == "S1"
                    else o.probabilities
                )
            )
            add(
                a.tier,
                a.kind,
                len(a.members),
                a.members,
                (scores, tuple(points[a.tier, i] for i in a.members)),
            )
        for (tier, i), p in points.items():
            keys = candidates[i].entities
            if not keys or not all((tier, e) in cat.entities for e in keys):
                continue
            atoms = [cat.entities[tier, e] for e in keys]
            vecs = [obs[a.key] for a in atoms]
            if any(o.invalid for o in vecs):
                add(tier, "S4", 1, (i,), ((1.0,), (p,)))
            else:
                score, tie = S4_Score1D().decode(vecs)
                add(
                    tier,
                    "S4",
                    1,
                    (i,),
                    ((float(tie),), (p if tie else est.estimate(score, atoms[0], cat),)),
                )
        for (tier, e), a in cat.entities.items():
            if not obs[a.key].invalid:
                add(tier, "atom", 1, a.members, (obs[a.key].probabilities, ()))
    if not origins:
        raise ValueError("no calibration inputs")
    rng = Random(seed)
    records = tuple(
        (*key, tuple(rng.sample(pool, min(samples, len(pool)))))
        for key, pool in sorted(pools.items())
    )
    return EmpiricalForecast(records, reference, prior_strength, tuple(origins))


def fit_cascade(training, policies, contract, *, epsilon, reference="tdec_9b", independent=False):
    """Pick the cheapest complete cascade within mean paired tolerance on cal.

    The policy grid and tolerance are inputs. Never tune on a study outcome.
    The return includes infeasible rows so rejected configurations remain visible.
    """
    from dataclasses import replace
    from math import isfinite

    from system.layer3.baselines import BandCascade, ProxyCascade
    from system.layer3.policies import StaticS0
    from system.runner import run

    from .metrics import evaluate

    if not isfinite(epsilon) or epsilon < 0 or not policies or not training:
        raise ValueError("expected training tasks, cascade grid and nonnegative tolerance")
    q = replace(contract, budget=float("inf"), utility_floor=None, epsilon=None)
    totals = [[] for _ in policies]
    for bundle, truth in training:
        meta = dict(bundle.provenance)
        if meta.get("split") != "cal" and ("split" in meta or not independent):
            raise ValueError("cascade fitting requires independent calibration data")
        ref = run(q, StaticS0(reference), bundle)
        for policy, results in zip(policies, totals, strict=True):
            if not isinstance(policy, (BandCascade, ProxyCascade)):
                raise TypeError("expected cascade policies")
            out = run(q, policy, bundle)
            metrics = evaluate(out, truth, reference=ref)
            results.append(
                (out.cost, metrics.paired_delta if out.stop_reason == "complete" else None)
            )
    rows = []
    for j, results in enumerate(totals):
        cost = sum(c for c, _ in results) / len(results)
        delta = (
            None
            if any(d is None for _, d in results)
            else sum(d for _, d in results) / len(results)
        )
        rows.append(
            {
                "index": j,
                "mean_cost": cost,
                "mean_delta": delta,
                "eligible": delta is not None and delta >= -epsilon,
            }
        )
    best = min(
        (r for r in rows if r["eligible"]),
        key=lambda r: (r["mean_cost"], -r["mean_delta"]),
        default=None,
    )
    return (policies[best["index"]] if best else None), rows
