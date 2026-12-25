"""Paid, tiny calibration panels and independent R6 execution. No test or gold lookup."""

from collections import Counter
from math import isclose

from round6.adapters import portable
from round6.adapters.portable import ROOT, TIERS, open_cal
from round6.contracts.query import Controls, Job, Requirements
from round6.runtime.check import check
from round6.runtime.ledger import NS, cap, debit
from round6.runtime.session import run
from round6.statistics.behavior import Behavior

from system.v2.contract import Budgets, QueryContract
from system.v2.costs import CostModel
from system.v2.gates import existence, witness_gate
from system.v2.layer2 import Executor, Request

from .tariffs import NAMES, PROFILES, quote

TASKS = ("biodex_reaction", "enron_entity", "go_grief", "esci_exact", "amazon_google")


def support(task):
    """Use only the free, cal, single-bucket public layout. Recheck with open_cal."""
    import pyarrow.dataset as ds

    assert task in TASKS
    portable._snapshot(task, ROOT)
    where = (
        (ds.field("task") == task)
        & (ds.field("split") == "cal")
        & (ds.field("bucket_id") == task + "::single::all")
        & (ds.field("requested_k") == 4)
        & (ds.field("size") == 4)
        & ds.field("has_observation")
        & ~ds.field("requires_bge")
    )
    public = portable._Rows(task, ROOT)
    (piece,) = ds.dataset(public._file("groups"), format="parquet").get_fragments()
    parts = piece.split_by_row_group(filter=where)
    if len(parts) >= piece.num_row_groups:
        raise ValueError("public group metadata cannot be isolated")
    rows = [
        row
        for part in parts
        for row in part.to_table(
            columns=["task", "split", "gid", "members"], filter=where, use_threads=False
        ).to_pylist()
    ]
    public._file("groups")
    gids, cids = [], []
    for row in sorted(rows, key=lambda x: x["gid"]):
        assert row["task"] == task and row["split"] == "cal" and len(row["members"]) == 4
        if set(cids).isdisjoint(row["members"]):
            gids.append(row["gid"])
            cids.extend(row["members"])
        if len(gids) == 8:
            break
    return tuple(cids), tuple(gids)


def subset(sl, tier, kind="S0"):
    return tuple(a for a in sl.bundle.actions if a.kind == kind and a.tier == tier)


def execute(task, cids, gids):
    sl = open_cal(task, cids, gids=gids)
    assert not sl.backend.used and not sl.bundle.observations
    costs = CostModel(sl.surface)
    budget = quote(costs, subset(sl, TIERS[0]))
    assert cap(budget / NS) == budget
    job = Job(
        Requirements(QueryContract(op=sl.op, limit=3, budgets=Budgets(exec=budget / NS))),
        Controls(probe=4, probe_tier=TIERS[0], widths=(1, 4, 8)),
    )
    result = run(job, sl.bundle, sl.catalog, costs, sl.backend)
    saved = sl.backend.used
    check(job, sl.bundle, sl.catalog, costs, result)
    index = {a.key: a for a in sl.bundle.actions}
    assert result.valid and saved == sl.backend.used == {x for w in result.waves for x in w["keys"]}
    assert result.spent_ns["exec"] == sum(result.spent_ns.values()) <= budget
    assert sum(debit(p) for w in result.waves for p in w["price"]) == result.spent_ns["exec"]
    waves = []
    for w in result.waves:
        counts = Counter((NAMES[index[x].tier], index[x].kind) for x in w["keys"])
        waves.append(
            (w["phase"], tuple((*k, v) for k, v in sorted(counts.items())), w["charged_ns"])
        )
    return {
        "budget": budget,
        "spent": result.spent_ns["exec"],
        "waves": waves,
        "returned": len(result.returned),
        "status": result.status,
        "projection": dict(sl.bundle.provenance)["projection"],
        "keys": portable._digest([w["keys"] for w in result.waves]),
    }


def paired(task, cids, gids):
    sl = open_cal(task, cids, gids=gids)
    costs = CostModel(sl.surface)
    assert not sl.backend.used and not sl.bundle.observations
    design = [(t, "S0") for t in TIERS] + [(TIERS[-1], g) for g in ("S1", "S2")]
    quotes = {k: costs.wave(subset(sl, *k)) for k in design}
    reserve = sum(debit(v) for d in quotes.values() for v in d.values())
    sl.backend.claim()
    assert sl.catalog.gates == {"theta0": 0.9, "theta1": 0.95, "theta_open": 0.5}
    executor = Executor(sl.backend, sl.catalog.gates)
    spent, records = 0, {}
    for t, g in design:
        actions = subset(sl, t, g)
        requests = [
            Request(
                a,
                "probe_group" if a.k else "probe_pair",
                predicted=quotes[t, g][a.key],
                fresh=(),  # All S0 receipts precede the diagnostic group calls.
                extra=True,
            )
            for a in actions
        ]
        assert len(requests) == (len(cids) if g == "S0" else len(gids))
        assert spent + quote(costs, actions) <= reserve
        results = executor.execute(requests)
        spent += sum(debit(r.charge) for r in results)
        if not all(r.valid and r.charge == r.request.predicted for r in results):
            raise RuntimeError((task, t, g, "invalid panel, retain paid cost", spent))
        records[t, g] = results
    assert spent == reserve and len(sl.backend.used) == 4 * len(cids) + 2 * len(gids)
    assert sl.backend.spent <= spent / NS + 1e-12
    by_id = {r.request.action.members[0]: r for r in records[TIERS[-1], "S0"]}
    truth = {i for i, r in by_id.items() if r.q >= 0.5}
    model = Behavior(sl.catalog)
    by_tier = {}
    for t in TIERS:
        scores = {r.request.action.members[0]: model.posterior(t, r.q) for r in records[t, "S0"]}
        assert scores.keys() == by_id.keys()
        measures = {}
        for label, (a, f) in PROFILES.items():
            assert all(a * p - f * (1 - p) != 0 for p in scores.values())
            selected = {i for i, p in scores.items() if a * p - f * (1 - p) >= 0}
            tp, fp, fn = len(truth & selected), len(selected - truth), len(truth - selected)
            measures[label] = (tp, fp, fn, a * tp - f * fp - (a - 1) * len(truth))
        by_tier[NAMES[t]] = (quote(costs, subset(sl, t)), measures)
    ref_cost = by_tier["9"][0]
    gates = {}
    for kind in ("S1", "S2"):
        groups = records[TIERS[-1], kind]
        config = sl.catalog.gates
        # Reconstruct a separate group-first path only after paying the whole panel.
        events = []
        for r in groups:
            assert not r.gate.verify
            fresh = tuple(range(len(r.request.action.members)))
            gate = (
                existence(r.q, fresh, config["theta_open"])
                if kind == "S1"
                else witness_gate(r.probs, fresh, config["theta0"], config["theta1"])
            )
            events.append(gate)
        needed = [
            r.request.action.members[j]
            for r, g in zip(groups, events, strict=True)
            for j in g.verify
        ]
        assert len(needed) == len(set(needed)) and set(needed) <= by_id.keys()
        # A separate counterfactual invoice, computed only after full diagnostic payment.
        group_fee = quote(costs, subset(sl, TIERS[-1], kind))
        fb_fee = quote(costs, [by_id[i].request.action for i in needed])
        gates[kind] = {
            "branches": dict(Counter(g.branch for g in events)),
            "verified": len(needed),
            "missed": len(truth - set(needed)),
            "gate": group_fee,
            "fallback": fb_fee,
            "total": group_fee + fb_fee,
            "ratio": (group_fee + fb_fee) / ref_cost,
            "critical": (ref_cost - fb_fee) / group_fee,
        }
    return {
        "rows": len(cids),
        "groups": len(gids),
        "ref": len(truth),
        "direct": by_tier,
        "gates": gates,
        "reserve": reserve,
        "spent": spent,
        "paid": len(sl.backend.used),
        "surface": sl.surface.version,
        "catalog": sl.catalog.version,
        "projection": dict(sl.bundle.provenance)["projection"],
    }


def panels():
    data = {}
    for task in TASKS:
        ids, gs = support(task)
        if not gs:
            data[task] = None
            continue
        trace = execute(task, ids, gs)
        measure = paired(task, ids, gs)
        assert trace["projection"] == measure["projection"]
        assert isclose(trace["budget"], measure["direct"]["0.8"][0], rel_tol=0, abs_tol=0)
        data[task] = (trace, measure)
    return data


if __name__ == "__main__":
    for task, result in panels().items():
        print(task, result)
