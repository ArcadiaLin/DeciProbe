"""Post-freeze diagnostics for §5. No policy or online state reads these data."""

from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import mean

from scipy.stats import binomtest, rankdata

from .metrics import paired_difference, utility


def reliability(probabilities, labels, bins=10):
    """Fixed-width ECE, tie-aware AUC, accuracy at .5 and Brier on common support."""
    if probabilities.keys() != labels.keys() or bins < 1:
        raise ValueError("unaligned probability domain or invalid bin count")
    pairs = [
        (p, labels[i]) for i, p in probabilities.items() if p is not None and labels[i] is not None
    ]
    n = len(pairs)
    if any(not 0 <= p <= 1 or y not in (0, 1) for p, y in pairs):
        raise ValueError("bad probability or label")
    if not n:
        return {
            "count": 0,
            "unknown": len(labels),
            "auc": None,
            "accuracy": None,
            "ece": None,
            "brier": None,
        }
    positive = sum(y for p, y in pairs)
    ranks = rankdata([p for p, y in pairs])
    auc = None
    if 0 < positive < n:
        auc = (
            fsum(rank for rank, (_, y) in zip(ranks, pairs, strict=True) if y)
            - positive * (positive + 1) / 2
        ) / (positive * (n - positive))
    residuals = Counter()
    for p, y in pairs:
        residuals[min(int(p * bins), bins - 1)] += p - y
    return {
        "count": n,
        "unknown": len(labels) - n,
        "auc": auc,
        "accuracy": mean(int((p >= 0.5) == y) for p, y in pairs),
        "ece": fsum(abs(v) for v in residuals.values()) / n,
        "brier": mean((p - y) ** 2 for p, y in pairs),
    }


def premise(scores, truth, contract, *, card_seconds, model, protocol):
    """One frozen DM or external baseline readout. External results stay offline."""
    if not model or not protocol or not isfinite(card_seconds) or card_seconds < 0:
        raise ValueError("missing model, readout protocol or measurement")
    metrics = reliability(scores, truth.labels)
    ordered = sorted(
        ((-p, i) for i, p in scores.items() if p is not None and contract.gain(p) >= -1e-15)
    )
    returned = [i for _, i in ordered[: contract.limit]]
    y = truth.labels
    u = None
    if None not in y.values():
        tp = sum(y[i] for i in returned)
        u = utility(tp, len(returned) - tp, sum(y.values()), contract.limit, contract.weights)
    return dict(
        model=model,
        protocol=protocol,
        card_seconds=card_seconds,
        utility=u,
        returned=returned,
        **metrics,
    )


def _purpose(w, a, prior_points):
    text = (w.purpose or w.reason).lower()
    for name in ("repair", "audit", "calibration", "probe", "pilot", "upgrade"):
        if name in text:
            return name
    if a.kind == "S4":
        return "materialization"
    if a.kind == "S0":
        if "verif" in text:
            return "fallback"
        if a.members[0] in prior_points:
            return "upgrade"
    return a.kind


def diagnostics(out, truth):
    """Describe executed work, residuals, per-wave marginal changes and routing bias."""
    from system.layer3.controls import extract_control_report

    labels = truth.labels
    decisions = {d.candidate_id: d for d in out.decisions}
    if labels.keys() != decisions.keys():
        raise ValueError("different evaluation domains")
    selected = set(out.returned)
    counts = Counter()
    costs = Counter()
    seen = set()
    affected = set()
    previous = set()
    waves = []
    for w in out.traces:
        increments = {d.candidate_id: d for d in w.updates}
        current = set(w.returned)
        delta = None
        if all(labels[i] is not None for i in current ^ previous):
            delta = paired_difference(current, previous, labels, out.contract.weights)
        actual = 0.0
        for a, o in zip(w.dispatched, w.observations, strict=True):
            cost = a.cost if o.card_seconds is None else o.card_seconds
            costs[_purpose(w, a, seen)] += cost
            actual += cost
            counts["calls"] += 1
            counts["invalid"] += int(o.invalid)
            affected.update(a.members)
            if a.kind == "S0":
                seen.add(a.members[0])
            if a.kind not in ("S1", "S2"):
                continue
            # Require a fully labeled group. Count skipped positives separately
            # from queued but unaffordable verifications.
            if any(labels[i] is None for i in a.members):
                counts["unlabeled_groups"] += 1
                continue
            pos = {i for i in a.members if labels[i]}
            closed = {
                i
                for i in a.members
                if i in increments and increments[i].source == a.kind + ":closed"
            }
            pending = {
                i
                for i in a.members
                if i in increments and increments[i].source == a.kind + ":pending"
            }
            counts["labeled_groups"] += 1
            counts["nonempty" if pos else "empty"] += 1
            counts["empty_open"] += int(not pos and bool(pending))
            counts["nonempty_closed"] += int(bool(pos & closed) and not pending)
            if a.kind == "S2" and len(pending) == 1 and closed:
                counts["witness_missed_items"] += len(pos & closed)
        waves.append(
            {
                "wave": w.wave,
                "entered": len(current - previous),
                "removed": len(previous - current),
                "updates": len(increments),
                "actual_delta": delta if w.wave or not out.contract.allow_prior else None,
                "predicted_gain": w.estimate.step_gain if w.estimate else None,
                "reserved": w.reserved.new,
                "cost": actual,
            }
        )
        previous = current
    if abs(fsum(costs.values()) - out.cost) > 1e-8 * max(1, out.cost):
        raise ValueError("cost attribution does not reconcile")
    routes = defaultdict(dict)
    for cid, d in decisions.items():
        routes[d.source][cid] = d.probability
    by_source = {name: reliability(ps, {i: labels[i] for i in ps}) for name, ps in routes.items()}
    tail = out.returned[: max(1, (len(labels) + 99) // 100)]
    return {
        "right_tail": {
            "n": len(tail),
            "expected_tp": fsum(decisions[i].probability for i in tail),
            "observed_tp": None
            if any(labels[i] is None for i in tail)
            else sum(labels[i] for i in tail),
        },
        "controls": extract_control_report(out),
        "processed_fraction": len(affected) / len(labels),
        "pointwise_fraction": len(seen) / len(labels),
        "decided_fraction": sum(
            d.source != "prior" and d.probability is not None for d in decisions.values()
        )
        / len(labels),
        "prior_returns": sum(decisions[i].source == "prior" for i in selected),
        "unfilled": None if out.contract.limit is None else out.contract.limit - len(selected),
        "expected_tp": fsum(decisions[i].probability for i in sorted(selected)),
        "observed_tp": None
        if any(labels[i] is None for i in selected)
        else sum(labels[i] for i in selected),
        "evidence": by_source,
        "counts": dict(counts),
        "costs": dict(costs),
        "waves": waves,
        "mean_abs_wave_cost_error": mean(abs(w["reserved"] - w["cost"]) for w in waves)
        if waves
        else None,
    }


def soft_proxy_delta(out, ref):
    """Expected-utility gap of the frozen return set under the reference soft probabilities."""
    gains = {d.candidate_id: out.contract.gain(d.probability) for d in ref.decisions}
    return fsum(gains[i] for i in out.returned) - fsum(gains[i] for i in ref.returned)


def certificate_check(cert, out, ref, metrics):
    if cert.spec.target == "hard":
        delta = metrics.proxy_delta
    else:
        delta = soft_proxy_delta(out, ref)
    if delta is None:
        raise ValueError("no complete proxy for auditing")
    return {
        "status": cert.status,
        "delta": delta,
        "covered": cert.lower - 1e-10 <= delta <= cert.upper + 1e-10,
        "false_certificate": cert.status == "certified" and delta < -cert.spec.epsilon - 1e-10,
        "reason": cert.reason,
        "lower": cert.lower,
        "upper": cert.upper,
        "slack": delta - cert.lower,
        "draws": len(cert.draws),
        "audit_cost": cert.cost,
        "total_cost": cert.total_cost,
    }


def certificate_summary(events):
    """Input includes all independent repeats of a single fixed design/target."""
    if not events:
        raise ValueError("no audit repetitions")
    count = sum(r["false_certificate"] for r in events)
    interval = binomtest(count, len(events)).proportion_ci()
    return {
        "runs": len(events),
        "false_rate": count / len(events),
        "false_interval": (interval.low, interval.high),
        "uncertified_rate": mean(r["status"] == "uncertified" for r in events),
        "violated_rate": mean(r["status"] == "violated" for r in events),
        "mean_total_cost": mean(r["total_cost"] for r in events),
        "certified_rate": mean(r["status"] == "certified" for r in events),
        "coverage": mean(r["covered"] for r in events),
        "mean_audit_cost": mean(r["audit_cost"] for r in events),
    }


def mechanism_comparison(
    trial,
    baseline,
    truth,
    *,
    target,
    property_holds=None,
    endpoints=None,
    seed,
    n_boot=1000,
    epsilon=0.0,
):
    """Same-tier, matched §5.4 contrast. Intervals condition on frozen selections.

    Independent property assignments must come from outside the policy. Utility
    differences are totals, so rescale the bootstrap mean by the fixed domain size.
    Re-ranking and scheduler randomness require independent runs as well.
    """
    from dataclasses import asdict

    from system.layer3.controls import extract_control_report

    from .stats import paired_cluster_bootstrap, paired_dyadic_bootstrap

    ids = sorted(truth.labels)
    if (
        trial.contract != baseline.contract
        or trial.provenance != baseline.provenance
        or trial.budget_mode != baseline.budget_mode
        or not ids
        or not isfinite(epsilon)
        or epsilon < 0
        or (property_holds is not None and type(property_holds) is not bool)
        or any(
            {d.candidate_id for d in result.decisions} != set(ids) for result in (trial, baseline)
        )
    ):
        raise ValueError("unmatched experiments or invalid property assignment")
    actions = [a for w in baseline.traces for a in w.dispatched]
    tiers = {a.tier for a in actions}
    if (
        len(tiers) != 1
        or any(a.kind != "S0" for a in actions)
        or any(
            a.tier not in tiers
            for w in trial.traces
            for a in w.dispatched
            if w.purpose not in ("probe", "audit", "repair")
        )
    ):
        raise ValueError("expected a same-tier pointwise control")
    entry = extract_control_report(trial)["admissions"].get(target)
    admitted = entry["initially_admitted"] if entry else None
    error = (
        None
        if admitted is None or property_holds is None
        else "correct"
        if admitted == property_holds
        else "false_accept"
        if admitted
        else "false_reject"
    )
    a, b = set(trial.returned), set(baseline.returned)
    report = {
        "target": target,
        "property_holds": property_holds,
        "admission": entry,
        "admission_error": error,
        "cost_ratio": trial.cost / baseline.cost if baseline.cost else None,
        "savings": baseline.cost - trial.cost,
        "affected_returns": len(a ^ b),
        "entered": sorted(a - b),
        "removed": sorted(b - a),
        "interval": None,
        "utility_delta": None,
        "lower_meets_tolerance": None,
    }
    if any(truth.labels[i] is None for i in a ^ b):
        return report
    n = len(ids)
    changes = [
        n * (int(i in a) - int(i in b)) * trial.contract.gain(truth.labels[i]) if i in a ^ b else 0
        for i in ids
    ]
    if endpoints is None:
        ci = paired_cluster_bootstrap(
            [truth.clusters[i] for i in ids], changes, [0] * n, n_boot=n_boot, seed=seed
        )
    else:
        left, right = zip(*(endpoints[i] for i in ids), strict=True)
        ci = paired_dyadic_bootstrap(left, right, changes, [0] * n, n_boot=n_boot, seed=seed)
    report["utility_delta"] = ci.difference
    if ci.clusters > 1:
        report["interval"] = asdict(ci)
        report["lower_meets_tolerance"] = ci.low >= -epsilon
    return report


def admission_summary(events):
    """Denominators include only runs with independent property assignments."""
    counts = Counter()
    for event in events:
        error = event["admission_error"]
        if error is None:
            counts["unknown"] += 1
            continue
        counts["positive" if event["property_holds"] else "negative"] += 1
        counts[error] += 1
    return {
        "counts": dict(counts),
        "false_accept_rate": counts["false_accept"] / counts["negative"]
        if counts["negative"]
        else None,
        "false_reject_rate": counts["false_reject"] / counts["positive"]
        if counts["positive"]
        else None,
    }
