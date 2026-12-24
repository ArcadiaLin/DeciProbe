"""Offline replay checks. The V3 scheduler cannot import this module or receive labels."""

from collections import Counter
from dataclasses import asdict
from math import fsum
from pathlib import Path

from eval.v2_eval import InventoryCheck, evaluate_result, gold_labels
from experiments import v3_pilot as pilot
from experiments.main4 import grid
from system.layer2.acquisition.common import digest
from system.layer2.acquisition.snapshot import Snapshot
from system.v2.audit import audit_result
from system.v2.utility import platt
from system.v3.waves import Prices

TOL = 1e-8


class Review:
    """Reconstruct obligations, ledger and V3 admission independently of policy state."""

    def __init__(self, data, cat, surface, folds):
        self.data, self.cat, self.folds = data, cat, folds
        self.prices = Prices(surface.call_cost)
        self.spec = {a.key: a for a in data.bundle.actions}
        self.direct = {(a.tier, a.members[0]): a for a in self.spec.values() if a.kind == "S0"}
        self.raw = {o.key: o for o in data.bundle.observations}
        self.check = InventoryCheck()
        self.check.verify(Snapshot(grid.WA["snapshot"]), data.task, data.split, data.bundle)
        self.gold = None

    def score(self, problem, doc, name, seed):
        data, q = self.data, problem.query
        v, p = doc["v3"], doc["provenance"]
        if (
            v["name"] != name
            or p["strategy"] != name
            or v["challenger"] != name.startswith("direct")
            or digest(v["contract"]) != digest(asdict(problem.contract))
            or digest(doc["config"]["contract"]) != digest(asdict(q))
            or (p["task"], p["split"], p["seed"]) != (data.task, data.split, seed)
            or p["snapshot"] != pilot.SNAPSHOT
            or p["catalog_version"] != self.cat.version
            or p["cost_model"] != pilot.PRICING
            or p["backend_provenance"]["surface_version"] != pilot.PRICING
        ):
            raise ValueError("changed task, contract, seed, program, catalog or prices")
        host = audit_result(doc, data.bundle)
        if not host.ok or doc["unfulfilled"] or doc["unverified"] or doc["overruns"]:
            raise ValueError(f"host audit failed: {host.failures[:3]}")
        tiers, kinds, purposes, widths, gates = (Counter() for _ in range(5))
        groups, pending, closed, touched = set(), set(), set(), set()
        paid, rank = {}, {t: i for i, t in enumerate(self.cat.tiers)}
        spent, holds = 0.0, []
        actual_cuts = {"scan": [], "upgrade": []}
        actual_fees = {"scan": [], "upgrade": []}
        challenger = v["challenger"]
        for wave in doc["waves"]:
            requests = wave.get("requests", [])
            if (challenger or name.startswith("B_opt_batch/")) and wave.get("rejected"):
                raise ValueError("planned wave was trimmed")
            if not requests:
                continue
            counts = Counter(r["tier"] for r in requests)
            if max(counts.values()) > 64:
                raise ValueError("width outside protocol")
            widths.update(map(str, counts.values()))
            checking = bool(pending)
            if checking and {r["key"] for r in requests} != pending:
                raise ValueError("wrong same-tier verification queue")
            pending.clear()
            charge = extra = 0.0
            for r, x in zip(requests, wave["results"], strict=True):
                a = self.spec[r["key"]]
                if (
                    r["account"] != "exec"
                    or not x["valid"]
                    or x["key"] != a.key
                    or (r["purpose"] == "verify") != checking
                    or not a.fingerprint
                    or not 0 < a.tokens < 32768
                ):
                    raise ValueError("invalid dispatch")
                fee = self.prices(a, counts[a.tier])
                if abs(fee - x["charge"]) > TOL:
                    raise ValueError("incorrect surface settlement")
                tiers[a.tier] += 1
                kinds[a.kind] += 1
                purposes[r["purpose"]] += 1
                charge += fee
                if challenger and not checking and touched.intersection(a.members):
                    raise ValueError("challenger reused an occupied candidate")
                touched.update(a.members)
                if a.kind == "S0":
                    c = a.members[0]
                    if c not in paid or rank[a.tier] > rank[paid[c][0]]:
                        paid[c] = (a.tier, self.raw[a.key].probabilities[1])
                    continue
                if (
                    not name.startswith("direct+groups")
                    or not problem.may_close
                    or a.bucket != f"{data.task}::single::all"
                    or a.k != 8
                    or len(a.members) < 2
                ):
                    raise ValueError("group unavailable in this contract or program")
                groups.update(a.members)
                gate = x["gate"]
                gates[f"{a.kind}/{gate['branch']}"] += 1
                for i, c in enumerate(a.members):
                    check = self.direct[a.tier, c]
                    # Even if no checks were actually triggered, the held amount
                    # must dominate *all* possible widths of every check.
                    extra += max(self.prices(check, w) for w in range(1, 65))
                    if i in gate["verify"]:
                        pending.add(check.key)
                    else:
                        closed.add(c)
            if abs(charge - wave["actual_cost"]) > TOL:
                raise ValueError("wave accounting mismatch")
            if name.startswith("B_opt_batch/"):
                purpose = requests[0]["purpose"]
                if (
                    purpose not in actual_cuts
                    or len(counts) != 1
                    or any(r["purpose"] != purpose for r in requests)
                    or (purpose == "scan" and actual_cuts["upgrade"])
                ):
                    raise ValueError("invalid DP stage")
                actual_cuts[purpose].append(len(requests))
                actual_fees[purpose].append(charge)
            if challenger and not checking:
                reserve = wave["policy"]["reserve"]
                hold = wave["policy"]["completion_hold"]
                if abs(reserve - charge - extra) > TOL or spent + hold > problem.cap + TOL:
                    raise ValueError("underreserved wave or completion")
                holds.append((reserve, hold))
            spent += charge
            if spent > problem.cap + TOL:
                raise ValueError("execution cap exceeded")
        if (
            pending
            or abs(spent - doc["ledger"]["exec"]["settled"]) > TOL
            or any(doc["ledger"][k]["settled"] for k in ("part", "tune", "audit"))
        ):
            raise ValueError("outstanding debt or unbalanced ledger")
        suffix = 0
        if name.startswith("B_opt_batch/"):
            stages = v["diagnostics"]["stages"]
            if [d["purpose"] for d in stages] not in (["scan"], ["scan", "upgrade"]):
                raise ValueError("missing DP certificate")
            for stage in stages:
                purpose = stage["purpose"]
                cuts = actual_cuts[purpose]
                if (
                    cuts != list(stage["widths"])
                    or sum(cuts) != stage["count"]
                    or abs(fsum(actual_fees[purpose]) - stage["cost"]) > TOL
                    or (problem.full and stage["count"] != stage["length"])
                ):
                    raise ValueError("DP cuts, stage cost or coverage mismatch")
            if actual_cuts["upgrade"] and len(stages) != 2:
                raise ValueError("unapproved upgrade")
        for reserve, hold in reversed(holds):
            suffix = reserve + (suffix if problem.full else 0)
            if abs(suffix - hold) > TOL:
                raise ValueError("completion suffix mismatch")
        if problem.full and not challenger:
            envelope = fsum(
                self.prices.upper(a)
                for a in self.direct.values()
                if a.tier in doc["config"]["tiers"]
            )
            if abs(v["full_hold"] - envelope) > TOL or envelope > problem.cap:
                raise ValueError("full baseline was not funded before dispatch")
        domain = set(doc["decisions"])
        done = set(paid)
        if problem.contract.coverage == "logical_full":
            done.update(closed)
        if problem.contract.coverage == "reference_full":
            done = {c for c, (t, _) in paid.items() if t == q.reference.tier}
        if problem.full and done != domain:
            raise ValueError("coverage failed")
        eligible = []
        for c, (t, raw) in paid.items():
            prob = (
                q.reference.decide(raw)
                if t == q.reference.tier
                else platt(raw, *self.cat.platt_ab(t))
            )
            if problem.contract.evidence == "reference_only" and (
                t != q.reference.tier or prob != 1
            ):
                continue
            gain = (q.r_tp + q.l_fn) * prob - q.l_fp * (1 - prob)
            if gain >= 0:
                eligible.append((-gain, c))
        returned = [c for _, c in sorted(eligible)[: q.limit]]
        if returned != v["returned"] or closed.intersection(returned):
            raise ValueError("V3 returned set does not match paid evidence")
        if (
            data.split == "test"
            and problem.full
            and not (v["forecast"] is not None and v["forecast"] <= q.epsilon_ref)
        ):
            raise ValueError("test plan has no ex ante quality clearance")

        # This is the first access to external labels. Neither they nor the
        # undispatched reference suffix are exposed to the host or policy.
        if self.gold is None:
            self.gold = (
                {}
                if data.split == "cal"
                else gold_labels(
                    data.task, data.split, labels_dir=Path(grid.WA["features_dir"]) / "eval_labels"
                )
            )
        metrics = evaluate_result(
            doc | {"returned": returned},
            data.task,
            data.split,
            gold=self.gold,
            bundle=data.bundle,
            inventory_check=self.check,
            require_clean_context=True,
        )
        if (
            metrics["reference_missing"]
            or not metrics["context_overflow_clean"]
            or (data.split == "test" and metrics["gold"]["n_labeled"] != len(domain))
        ):
            raise ValueError("missing labels or invalid input context")
        ref = {
            c: q.reference.decide(self.raw[self.direct[q.reference.tier, c].key].probabilities[1])
            for c in domain
        }
        returned_set = set(returned)
        fold_gain = [0.0] * pilot.FOLDS
        if data.split == "cal":
            for c in returned:
                fold_gain[self.folds[c]] += q.A if ref[c] else -q.F
        missed = sum(ref[c] for c in domain - returned_set)
        false_pos = sum(1 - ref[c] for c in returned)
        loss = q.A * missed + q.F * false_pos
        if abs(loss + metrics["realized_paired_vs_reference"]) > TOL:
            raise ValueError("paired utility disagrees with direct count")
        return {
            "program": name,
            "seed": seed,
            "split": data.split,
            "task": data.task,
            "n": len(domain),
            "cap": problem.cap,
            "audit_ok": True,
            "warnings": host.warnings,
            "exec_cost": spent,
            "loss": loss,
            "forecast": v["forecast"],
            "quality_met": metrics["realized_floor_met"],
            "utility": metrics["realized_utility"],
            "reference": metrics["reference"],
            "gold": metrics["gold"],
            "fold_gain": fold_gain,
            "returned": digest(returned),
            "closed_fn": sum(ref[c] for c in closed),
            "closed": len(closed),
            "direct": len(paid),
            "groups": len(groups),
            "tiers": dict(tiers),
            "kinds": dict(kinds),
            "purposes": dict(purposes),
            "widths": dict(widths),
            "branches": dict(gates),
            "stop": doc["stop_reason"],
            "policy": v["diagnostics"],
            "cpu": doc["cpu_seconds"],
            "wall": v["wall"],
        }
