"""Offline V3 checks. Reconstruct slots without the router or its incremental index."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from math import fsum
from pathlib import Path

from eval.v2_eval import evaluate_result, gold_labels
from experiments import v3_slice1 as s1
from experiments.v3_slice3_fit import MOVIE
from experiments.v3_slice3_host import FILL, MODES, execute
from system.contracts import Observation
from system.v2.audit import audit_result

TOL = 1e-8


class Receipts:
    """Reveal a recorded wave only after matching the whole outgoing key sequence."""

    def __init__(self, waves):
        self.batches = iter(
            tuple(
                Observation(x["key"], (1 - x["q"], x["q"]), card_seconds=x["charge"])
                for x in wave["results"]
            )
            for wave in waves
            if wave.get("requests")
        )

    def execute(self, actions):
        batch = next(self.batches, ())
        if not batch or tuple(a.key for a in actions) != tuple(o.key for o in batch):
            raise ValueError("dispatch cannot be reproduced from the paid prefix")
        return batch

    def provenance(self):
        return {"source": "receipt prefix audit"}


def replay_prefix(doc, public, p, cat, prices, model, name, seed):
    """No snapshot, gold labels, hidden reference table or future features at this boundary."""
    ledger = Receipts(doc["waves"])
    replay = execute(public, public, p, cat, prices, model, name, seed, paid_backend=ledger)
    fields = ("waves", "ledger", "config", "returned", "stop_reason")
    if (
        next(ledger.batches, None) is not None
        or any(s1.digest(replay[k]) != s1.digest(doc[k]) for k in fields)
        or replay["v3"]["returned"] != doc["v3"]["returned"]
        or s1.digest(replay["v3"]["stages"]) != s1.digest(doc["v3"]["stages"])
    ):
        raise ValueError("changed decisions, price, plan or stop given the same paid history")


def check_account(x, before, held):
    if (
        abs(x["settled"] - before) > TOL
        or abs(x["new"] - held) > TOL
        or abs(x["inflight"]) > TOL
        or abs(x["committed"]) > TOL
    ):
        raise ValueError("reservation or settlement mismatch")


def count(q, results, labels):
    tp = sum(labels[c] for c in results)
    return q.A * tp - q.F * (len(results) - tp) - q.l_fn * min(q.K, sum(labels.values()))


def reconstruct(doc, p, name, spec, raw, cat, prices):
    """All comparisons to reference or gold happen after this function returns."""
    q, k = p.query, p.query.limit
    ref = q.reference.tier
    tiers, widths, events, payments = (Counter() for _ in range(4))
    paid, ranked, leaders = {}, [], set()
    first, first_bill, first_wave, first_requests = None, None, None, None
    first_dispatch = None
    charges = []
    calls = []
    certified = revised = after_removals = after_new = 0
    summed = joint = 0.0
    spent = 0.0
    terminal = None
    for i, w in enumerate(doc["waves"], 1):
        reqs = w.get("requests", [])
        diag = w["policy"]
        if terminal or w["wave"] != i:
            raise ValueError("wave out of sequence")
        if (name in MODES or name in FILL or name.startswith("B_opt_batch/")) and w["rejected"]:
            raise ValueError("priced plan changed during reservation")
        if name in MODES:
            mu = -ranked[k - 1][0] if k and len(ranked) >= k else 0.0
            if (
                diag["eligible"] != len(ranked)
                or diag["confirmed"] != certified
                or abs(diag["mu"] - mu) > TOL
                or (not MODES[name].feedback or i == 1)
                and diag["revised"]
            ):
                raise ValueError("wrong opportunity price or premature feedback")
            revised += diag["revised"]
        if not reqs:
            terminal = w["stop"]
            check_account(w["ledger_reserved"]["exec"], spent, 0.0)
            continue
        by_tier = Counter(r["tier"] for r in reqs)
        if len(reqs) > 64 or w.get("closed") or w.get("obligations_new"):
            raise ValueError("unsupported width, closure or obligation")
        widths.update(map(str, by_tier.values()))
        batch, touched = [], set()
        for r, x in zip(reqs, w["results"], strict=True):
            a = spec[r["key"]]
            (c,) = a.members
            if (
                a.kind != "S0"
                or not a.fingerprint
                or not 0 < a.tokens < 32768
                or not x["valid"]
                or x["key"] != a.key
                or r["tier"] != a.tier
                or r["members"] != [c]
                or r["extra"]
                or r["account"] != "exec"
                or c in touched
                or x["q"] != raw[a.key].probabilities[1]
            ):
                raise ValueError("unmatched point, hidden receipt or duplicate")
            touched.add(c)
            if c in paid:
                if a.tier != ref or paid[c][0] == ref or r["purpose"] != "upgrade":
                    raise ValueError("upgrade must supersede a paid lower tier")
                kind = "seat" if c in leaders else "bench"
            else:
                if r["purpose"] != "scan":
                    raise ValueError("review before purchase")
                kind = "scan"
            fee = prices(a, by_tier[a.tier])
            if (
                abs(fee - x["charge"]) > TOL
                or abs(fee - r["predicted"]) > TOL
                or name in MODES
                and diag["source"] != kind
            ):
                raise ValueError("wrong membership or actual width price")
            events[kind] += 1
            payments[kind] += fee
            tiers[a.tier] += 1
            batch.append(fee)
            prob = (
                q.reference.decide(x["q"])
                if a.tier == ref
                else s1.platt(x["q"], *cat.platt_ab(a.tier))
            )
            paid[c] = (a.tier, prob)
            certified += int(a.tier == ref and prob == 1)
        charge = fsum(batch)
        calls.append([r["key"] for r in reqs])
        if i == 1:
            first_dispatch = s1.digest(calls)
        charges.append(charge)
        check_account(w["ledger_reserved"]["exec"], spent, charge)
        spent = fsum(charges)
        check_account(w["ledger"]["exec"], spent, 0.0)
        if (
            spent > p.cap + TOL
            or abs(charge - w["actual_cost"]) > TOL
            or abs(charge - w["predicted_cost"]) > TOL
        ):
            raise ValueError("underreserved or overspent")
        if name in MODES:
            if abs(diag["fee"] - charge) > TOL or diag["delta"] <= 0:
                raise ValueError("incorrect wave quote")
            summed += diag["summed"]
            joint += diag["delta"]
        ranked = sorted(
            (-gain, c)
            for c, (t, prob) in paid.items()
            if (p.contract.evidence == "any_direct" or (t == ref and prob == 1))
            and (gain := q.A * prob - q.F * (1 - prob)) >= 0
        )
        chosen = {c for _, c in ranked[:k]}
        if p.contract.evidence == "any_direct" and (
            w["returned_size"] != len(chosen)
            or w["returned_added"] != sorted(chosen - leaders)
            or w["returned_removed"] != sorted(leaders - chosen)
        ):
            raise ValueError("wrong host return transition")
        if first is not None:
            after_removals += len(leaders - chosen)
            after_new += len(chosen - leaders)
        elif k and len(chosen) == k:
            first, first_bill, first_wave = sorted(chosen), spent, i
            first_requests = s1.digest(calls)
        leaders = chosen
    returned = [c for _, c in ranked[:k]]
    proof = k is not None and len(returned) == k and all(paid[c] == (ref, 1) for c in leaders)
    if (
        returned != doc["v3"]["returned"]
        or len(returned) > q.K
        or (k != 0 and (not terminal or terminal != doc["stop_reason"]))
        or (terminal == "reference_saturated" and (not proof or p.full or q.has_floor))
        or (terminal == "quota_filled" and len(leaders) != k)
        or any(doc["ledger"][a]["settled"] for a in ("part", "tune", "audit"))
    ):
        raise ValueError("wrong result, termination certificate or resource account")
    check_account(doc["ledger"]["exec"], spent, 0.0)
    return {
        "exec_cost": spent,
        "unused": p.cap - spent,
        "tiers": dict(tiers),
        "events": dict(events),
        "payments": dict(payments),
        "widths": dict(widths),
        "waves": len(charges),
        "direct": len(paid),
        "returned": s1.digest(returned),
        "requests": s1.digest(calls),
        "stop": doc["stop_reason"],
        "first_requests": first_requests,
        "first_set": s1.digest(first) if first is not None else None,
        "final_set": s1.digest(sorted(leaders)),
        "first_dispatch": first_dispatch,
        "saturated": proof,
        "confirmed": sum(paid[c] == (ref, 1) for c in leaders),
        "revised": revised,
        "first_bill": first_bill,
        "first_wave": first_wave,
        "after_added": after_new,
        "after_removed": after_removals,
        "different_final": len(leaders - set(first)) if first is not None else None,
        "summed": summed,
        "joint": joint,
    }, first


class Review(s1.Review):
    def score(self, p, doc, name, seed):
        data, q, v, prov = self.data, p.query, doc["v3"], doc["provenance"]
        if (
            v["name"] != name
            or prov["strategy"] != name
            or s1.digest(v["contract"]) != s1.digest(asdict(p.contract))
            or s1.digest(doc["config"]["contract"]) != s1.digest(asdict(q))
            or (prov["task"], prov["split"], prov["seed"]) != (data.task, data.split, seed)
            or prov["snapshot"] != s1.pilot.SNAPSHOT
            or prov["catalog_version"] != self.cat.version
            or prov["cost_model"] != s1.pilot.PRICING
            or prov["backend_provenance"]["surface_version"] != s1.pilot.PRICING
        ):
            raise ValueError("wrong contract, catalog, pricing or trajectory identity")
        host = audit_result(doc, data.bundle)
        if not host.ok or doc["overruns"] or doc["unfulfilled"] or doc["unverified"]:
            raise ValueError(f"host audit failed: {host.failures[:3]}")
        path, first = reconstruct(doc, p, name, self.spec, self.raw, self.cat, self.prices)
        if self.gold is None:
            self.gold = (
                {}
                if data.split == "cal"
                else gold_labels(
                    data.task,
                    data.split,
                    labels_dir=Path(s1.grid.WA["features_dir"]) / "eval_labels",
                )
            )
        result = v["returned"]
        score = evaluate_result(
            doc | {"returned": result},
            data.task,
            data.split,
            gold=self.gold,
            bundle=data.bundle,
            inventory_check=self.check,
            require_clean_context=True,
        )
        if (
            score["reference_missing"]
            or not score["context_overflow_clean"]
            or (data.split == "test" and score["gold"]["n_labeled"] != len(doc["decisions"]))
        ):
            raise ValueError("incomplete reference or external coverage")
        tier = q.reference.tier
        ref = {
            c: q.reference.decide(self.raw[self.direct[tier, c].key].probabilities[1])
            for c in doc["decisions"]
        }
        loss = q.A * (min(q.K, sum(ref.values())) - sum(ref[c] for c in result))
        loss += q.F * sum(1 - ref[c] for c in result)
        if abs(loss + score["realized_paired_vs_reference"]) > TOL:
            raise ValueError("inconsistent reference difference")
        values = {}
        for label, labels in (("reference", ref), ("gold", self.gold)):
            if labels and score[label]["utility"] != count(q, result, labels):
                raise ValueError("inconsistent utility")
            values[label] = score[label]
            values[f"first_{label}"] = count(q, first, labels) if labels and first else None
        g = score["gold"]
        values["official_f1"] = (
            2 * g["tp"] / (len(result) + min(q.K, g["M"])) if g and data.task == MOVIE else None
        )
        return (
            path
            | values
            | {
                "program": name,
                "seed": seed,
                "task": data.task,
                "n": len(ref),
                "split": data.split,
                "loss": loss,
                "cap": p.cap,
                "audit_ok": True,
                "warnings": host.warnings,
                "cpu": doc["cpu_seconds"],
                "wall": v["wall"],
            }
        )
