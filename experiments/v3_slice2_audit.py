"""Post-freeze verifier of conditional calls, evidence, truncation and actual charges."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from math import fsum
from pathlib import Path

from eval.v2_eval import evaluate_result, gold_labels
from experiments import v3_pilot as pilot
from experiments.main4 import grid
from experiments.v3_slice1_audit import TOL, Review
from system.layer2.acquisition.common import digest
from system.v2.audit import audit_result
from system.v2.gates import existence, witness_gate
from system.v2.layer1 import seeded_permutation
from system.v2.utility import platt
from system.v3.stages import Prefix, Rolling


def audit_path(problem, program, doc, data, cat, prices, raw, spec, direct, seed):
    """Use the frozen menu and charged receipts. Do not invoke either online router."""
    q = problem.query
    ref = q.reference
    domain = {c.candidate_id for c in data.bundle.candidates}
    is_prefix = isinstance(program, Prefix)
    if is_prefix:
        bm = {c.candidate_id: dict(c.features)["bm25"] for c in data.bundle.candidates}
        seq = sorted(seeded_permutation(domain, seed), key=lambda c: -bm[c])
        program = program.bind(problem, prices, {c: i for i, c in enumerate(seq)})
    static = not isinstance(program, Rolling)
    choices = program.choices if static else (*program.initial, *program.direct)
    available = {x.action.key: x for x in choices}
    diag = doc["v3"]["diagnostics"]
    if static and (diag["funding"] != asdict(program.funding) or diag["capped"] != program.capped):
        raise ValueError("changed review limit")
    counters = {
        k: Counter() for k in ("kinds", "purposes", "tiers", "widths", "branches", "review_source")
    }
    pending, groups, touched, closed, used = set(), set(), set(), set(), set()
    paid, routes, initial, ready = {}, {}, {}, {}
    ordered, upgrades, holds, high_charges = [], [], [], []
    spent = 0.0
    limit = program.funding.limit if static else len(domain)
    in_review = False
    marked = set()

    def maximum(action):
        key = action.tier, action.kind, action.tokens
        if key not in maxima:
            maxima[key] = max(prices(action, w) for w in range(1, 65))
        return maxima[key]

    def priority(c):
        p = initial[c]
        if static and program.by_distance:
            return abs(p - q.F / (q.A + q.F)), c
        value = q.A * p
        if problem.contract.evidence == "any_direct":
            value = min(value, q.F * (1 - p))
        return -value, c

    def check_suffix():
        suffix = 0.0
        for bill, balance in reversed(high_charges):
            suffix += bill
            if abs(suffix - balance) > TOL:
                raise ValueError("underfunded review suffix")
        high_charges.clear()

    maxima = {}
    for wave in doc["waves"]:
        requests = wave.get("requests", ())
        if wave.get("rejected"):
            raise ValueError("host trimmed a planned call")
        if not requests:
            continue
        kind = requests[0]["purpose"]
        width = len(requests)
        if (
            kind not in ("group", "scan", "verify", "upgrade")
            or width > 64
            or len({r["tier"] for r in requests}) != 1
            or any(r["purpose"] != kind for r in requests)
        ):
            raise ValueError("mixed or invalid wave")
        counters["widths"][str(width)] += 1
        if bool(pending) != (kind == "verify") or (
            pending and pending != {r["key"] for r in requests}
        ):
            raise ValueError("all same-tier checks must settle first")
        pending.clear()
        main = kind in ("group", "scan")
        tags = wave["policy"].get("bands", ())
        if len(tags) != (width if main else 0):
            raise ValueError("missing continuation identity")
        if main and in_review:
            if static or ready:
                raise ValueError("unsettled second stage")
            check_suffix()
            in_review = False
        if kind == "upgrade" and not in_review:
            ordered.extend(sorted(ready, key=priority))
            in_review = True
        liability = fsum(maximum(a) for a in ready.values()) if main and not static else 0.0
        charge = extra = 0.0
        for i, (r, out) in enumerate(zip(requests, wave["results"], strict=True)):
            a = spec[r["key"]]
            cid = a.members[0]
            if (
                a.key in used
                or r["account"] != "exec"
                or not out["valid"]
                or out["key"] != a.key
                or not a.fingerprint
                or not 0 < a.tokens < 32768
                or r["tier"] != a.tier
                or tuple(r["members"]) != a.members
                or r["kind"] != a.kind
            ):
                raise ValueError("invalid or repeated action")
            used.add(a.key)
            fee = prices(a, width)
            if abs(fee - out["charge"]) > TOL:
                raise ValueError("incorrect width-dependent fee")
            charge += fee
            for k, v in (("kinds", a.kind), ("purposes", kind), ("tiers", a.tier)):
                counters[k][v] += 1
            if main:
                key = a.key, tags[i]
                x = available.get(key)
                if (
                    x is None
                    or x.first.action != a
                    or touched.intersection(a.members)
                    or (a.kind == "S0") != (kind == "scan")
                ):
                    raise ValueError("unknown or overlapping conditional block")
                marked.add(key)
                touched.update(a.members)
                for c in a.members:
                    routes[c] = x
                liability += fsum(maximum(h) for h in x.high)
            if kind == "group":
                if not (
                    problem.may_close
                    and a.k == 8
                    and len(a.members) > 1
                    and a.bucket == f"{data.task}::single::all"
                    and a.kind in ("S1", "S2")
                ):
                    raise ValueError("illegal closure")
                probs = raw[a.key].probabilities
                positions = tuple(range(len(a.members)))
                gate = (
                    existence(probs[1], positions, cat.gates["theta_open"])
                    if a.kind == "S1"
                    else witness_gate(probs, positions, cat.gates["theta0"], cat.gates["theta1"])
                )
                counters["branches"][f"{a.kind}/{gate.branch}"] += 1
                groups.update(a.members)
                for j, c in enumerate(a.members):
                    call = direct[a.tier, c]
                    extra += maximum(call)
                    if j in gate.verify:
                        pending.add(call.key)
                    else:
                        closed.add(c)
                continue
            if a.kind != "S0" or cid in closed:
                raise ValueError("closed candidate used as direct evidence")
            if kind == "upgrade":
                if (
                    cid not in ready
                    or ready[cid] != a
                    or cid not in paid
                    or a.tier != ref.tier
                    or len(upgrades) >= min(limit, len(ordered))
                    or ordered[len(upgrades)] != cid
                ):
                    raise ValueError("unpaid, reordered or excessive upgrade")
                counters["review_source"][routes[cid].first.action.kind] += 1
                upgrades.append(cid)
                del ready[cid]
            elif cid in paid or a.tier != routes[cid].first.action.tier:
                raise ValueError("repeated or wrong-tier primary decision")
            score = raw[a.key].probabilities[1]
            p = ref.decide(score) if a.tier == ref.tier else platt(score, *cat.platt_ab(a.tier))
            paid[cid] = (a.tier, p)
            if kind != "upgrade":
                initial[cid] = p
                band = routes[cid].band
                if band and band.low <= p < band.high:
                    ready[cid] = direct[ref.tier, cid]
        if abs(wave["actual_cost"] - charge) > TOL:
            raise ValueError("wave settlement")
        if kind != "verify":
            reserve, hold = wave["policy"]["reserve"], wave["policy"]["completion_hold"]
            if abs(reserve - charge - extra) > TOL or spent + hold > problem.cap + TOL:
                raise ValueError("incorrect wave reserve")
            if main and static:
                holds.append((reserve, hold))
            if main and not static and abs(hold - reserve - liability) > TOL:
                raise ValueError("unfunded conditional upgrades")
            if kind == "upgrade":
                high_charges.append((charge, hold))
        spent += charge
        if spent > problem.cap + TOL:
            raise ValueError("hard cap")
    check_suffix()
    if static:
        if marked != set(available):
            raise ValueError("missing mandatory blocks")
        if not in_review:
            ordered = sorted(ready, key=priority)
        possible = sorted((maximum(h) for x in choices for h in x.high), reverse=True)
        suffix = fsum(possible[:limit])
        if abs(suffix - program.funding.high) > TOL or (
            not program.capped and limit != len(possible)
        ):
            raise ValueError("incorrect worst-case top-m hold")
        for fee, remaining in reversed(holds):
            suffix += fee
            if abs(suffix - remaining) > TOL:
                raise ValueError("unfunded first-stage suffix")
        if suffix > problem.cap + TOL:
            raise ValueError("initial reserve exceeds cap")
    if (
        pending
        or upgrades != ordered[:limit]
        or set(ordered[limit:]) != set(ready)
        or diag["triggered"] != len(ordered)
        or diag["dropped"] != len(ready)
        or abs(spent - doc["ledger"]["exec"]["settled"]) > TOL
        or any(doc["ledger"][a]["settled"] for a in ("part", "tune", "audit"))
    ):
        raise ValueError("unpaid checks, missing upgrade or account mismatch")
    done = set(paid)
    if problem.contract.coverage == "logical_full":
        done.update(closed)
    if problem.contract.coverage == "reference_full":
        done = {c for c, (t, _) in paid.items() if t == ref.tier}
    if problem.full and done != domain:
        raise ValueError("coverage obligation")
    eligible = []
    for c, (t, p) in paid.items():
        if problem.contract.evidence == "reference_only" and (t != ref.tier or p != 1):
            continue
        gain = q.A * p - q.F * (1 - p)
        if gain >= 0:
            eligible.append((-gain, c))
    returned = [c for _, c in sorted(eligible)]
    if returned != doc["v3"]["returned"] or closed.intersection(returned):
        raise ValueError("frozen output differs from paid eligibility")
    return (
        {
            **{k: dict(v) for k, v in counters.items()},
            "exec_cost": spent,
            "direct": len(paid),
            "groups": len(groups),
            "closed": len(closed),
        },
        closed,
        initial,
        ordered,
        len(upgrades),
    )


class ConditionalReview(Review):
    """The original verifier remains in use for every original baseline."""

    def conditional(self, problem, doc, name, seed, program, forecast):
        data, q = self.data, problem.query
        v, p = doc["v3"], doc["provenance"]
        if (
            v["name"] != name
            or p["strategy"] != name
            or v["forecast"] != forecast
            or digest(v["contract"]) != digest(asdict(problem.contract))
            or digest(doc["config"]["contract"]) != digest(asdict(q))
            or (p["task"], p["split"], p["seed"]) != (data.task, data.split, seed)
            or p["snapshot"] != pilot.SNAPSHOT
            or p["catalog_version"] != self.cat.version
            or p["cost_model"] != pilot.PRICING
            or p["backend_provenance"]["surface_version"] != pilot.PRICING
            or doc["stop_reason"] != "conditional_stages_complete"
        ):
            raise ValueError("changed program, conditions or evidence source")
        if data.split == "test" and problem.full and (forecast is None or forecast > q.epsilon_ref):
            raise ValueError("no prior quality clearance")
        host = audit_result(doc, data.bundle)
        if not host.ok or doc["unverified"] or doc["unfulfilled"] or doc["overruns"]:
            raise ValueError(f"V2 host integrity failure: {host.failures[:2]}")
        stats, closed, initial, order, performed = audit_path(
            problem,
            program,
            doc,
            data,
            self.cat,
            self.prices,
            self.raw,
            self.spec,
            self.direct,
            seed,
        )
        if self.gold is None:
            self.gold = (
                {}
                if data.split == "cal"
                else gold_labels(
                    data.task, data.split, labels_dir=Path(grid.WA["features_dir"]) / "eval_labels"
                )
            )
        result = v["returned"]
        metrics = evaluate_result(
            doc | {"returned": result},
            data.task,
            data.split,
            gold=self.gold,
            bundle=data.bundle,
            inventory_check=self.check,
            require_clean_context=True,
        )
        domain = set(doc["decisions"])
        if (
            metrics["reference_missing"]
            or not metrics["context_overflow_clean"]
            or data.split == "test"
            and metrics["gold"]["n_labeled"] != len(domain)
        ):
            raise ValueError("unavailable labels or invalid context")
        y = {
            c: q.reference.decide(self.raw[self.direct[q.reference.tier, c].key].probabilities[1])
            for c in domain
        }
        selected = set(result)
        loss = q.A * sum(y[c] for c in domain - selected) + q.F * sum(1 - y[c] for c in selected)
        if abs(loss + metrics["realized_paired_vs_reference"]) > TOL:
            raise ValueError("independent reference loss mismatch")
        fold = [0.0] * pilot.FOLDS
        if data.split == "cal":
            for c in selected:
                fold[self.folds[c]] += q.A if y[c] else -q.F
        repairs = []
        for c in order:
            admitted = (
                problem.contract.evidence == "any_direct"
                and q.A * initial[c] - q.F * (1 - initial[c]) >= 0
            )
            repairs.append(0 if admitted == bool(y[c]) else q.A if y[c] else q.F)
        clipped = fsum(repairs[performed:])
        if clipped > loss + TOL:
            raise ValueError("impossible truncation loss")
        return stats | {
            "program": name,
            "seed": seed,
            "split": data.split,
            "task": data.task,
            "n": len(domain),
            "cap": problem.cap,
            "audit_ok": True,
            "warnings": host.warnings,
            "loss": loss,
            "forecast": forecast,
            "quality_met": metrics["realized_floor_met"],
            "utility": metrics["realized_utility"],
            "reference": metrics["reference"],
            "gold": metrics["gold"],
            "fold_gain": fold,
            "returned": digest(result),
            "closed_fn": sum(y[c] for c in closed),
            "stop": doc["stop_reason"],
            "policy": v["diagnostics"],
            "cpu": doc["cpu_seconds"],
            "wall": v["wall"],
            "truncation_loss": clipped,
            "repaired": fsum(repairs[:performed]),
            "repair_curve": repairs if data.split == "cal" and problem.full else None,
        }
