"""Synthetic four-pair Join. No hypothetical joint table enters the planner."""

from physical import World

from .wire import parse, sample


def certified_sample(*, feedback=False):
    doc = sample()
    doc.pop("hypotheses")
    doc.pop("library")
    doc["domain"] = {
        "identity": "calibrated-gates",
        "op": "join",
        "items": [[str(i // 2), str(i)] for i in range(4)],
    }
    q = doc["query"]
    q.update(min_score="1/2", monitor=[], coverage=[{"kind": "logical", "need": 4}])
    q["budget"].update(
        caps={"part": 0, "exec": 25, "tune": 0, "audit": 0}, pools=[], minimize=["exec"]
    )
    gate = ["1/2", "1/2"]
    d = doc["device"]
    d.update(
        width=2,
        extra=[],
        layouts=[
            {"kind": kind, "tier": 0, "side": "L", "gates": [gate], "width": 2, "fresh": True}
            for kind in ("S1", "S2")
        ],
        rates={"S0.0": [6, 5], "S1.0": [2], "S2.0": [3]},
        guaranteed=[f"S0.0.{i}" for i in range(4)],
    )
    counts = []
    for i, kind, shut, opened, witnesses, missed in (
        (0, "S1", 120, 8, [], 0),
        (0, "S2", 108, 8, [5, 7], 1),
        (2, "S1", 62, 66, [], 8),
        (2, "S2", 94, 4, [25, 5], 0),
    ):
        counts.append(
            {
                "key": f"{kind}.0.L.{i}.{i + 1}",
                "members": [i, i + 1],
                "gate": gate,
                "closed": shut,
                "full": opened,
                "witnesses": witnesses,
                "missed": missed,
                "cost_drift": 0,
                "loss_drift": 0,
            }
        )
    doc["target"] = {
        "risk": "certified-cost",
        "epsilon": "1/12",
        "randomize": False,
        "stationary": True,
        "calibration": {
            "source": {
                "name": "synthetic-paired-counts",
                "scope": doc["domain"]["identity"],
                "version": "fixture-v1",
                "unit": "independent two-member group",
                "kind": "envelope",
                "basis": "synthetic fixed-size samples at each frozen gate, stationary marginal means",
            },
            "version": d["version"],
            "protocol": doc["reference"]["protocol"],
            "ref": 0,
            "threshold": "1/2",
            "tie_positive": True,
            "k": 1,
            "fixed": True,
            "delta": "1/10",
            "bits": 12,
            "histograms": counts,
        },
    }
    if feedback:
        doc["target"]["feedback"] = True
        q["budget"]["caps"]["exec"] = 22
    doc["work"] = {"states": 512}
    return doc


def calibrated(*, feedback=False):
    from .scenarios import Example

    task, _ = parse(certified_sample(feedback=feedback))
    rows = []
    for a, b, truth in (
        ((0,), (0, 1, 0, 0), (0, 0, 1, 0)),
        ((1,), (0, 0, 0, 1), (1, 0, 1, 1)),
        ((), (), (0, 0, 0, 0)),
        ((0,), (1, 0, 0, 0), (1, 0, 0, 0)),
    ):
        reads = {f"S0.0.{i}": (v,) for i, v in enumerate(truth)}
        reads.update(
            {"S1.0.L.0.1": a, "S1.0.L.2.3": (1,), "S2.0.L.0.1": (0, 0, 0, 1), "S2.0.L.2.3": b}
        )
        rows.append(World((), truth, reads))
    return Example(task, tuple(rows), "汇总下的条件切换" if feedback else "校准汇总与逻辑覆盖")


def pooled_sample():
    """One paired reference sample, two target groups with different witness tariffs."""
    doc = certified_sample()
    doc["device"]["layouts"] = doc["device"]["layouts"][1:]
    prices = doc["device"]["rates"]
    for i, fee in enumerate((3, 9, 9, 3)):
        prices[f"S0.0.{i}"] = [fee, 5]
    doc["query"]["budget"]["caps"]["exec"] = 26
    target = doc["target"]
    target.update(epsilon="1/16", feedback=True)
    cal = target["calibration"]
    del cal["k"], cal["histograms"]
    cal["source"].update(
        name="synthetic-cohorts",
        basis="synthetic iid calibration groups, fixed gate, all local quotas and fallback events",
    )
    cal["cohorts"] = [
        {
            "name": "paired-joins",
            "basis": "synthetic joint cell laws, TV allowances simultaneous for both targets",
            "kind": "S2",
            "gate": ["1/2", "1/2"],
            "cells": [
                {"branch": j, "positives": t, "confirmed": h, "frequency": n}
                for j, t, h, n in (
                    ("closed", 0, 0, 184),
                    ("full", 2, 2, 8),
                    (0, 1, 1, 44),
                    (0, 2, 1, 16),
                    (1, 1, 1, 4),
                )
            ],
            "targets": [
                {"key": f"S2.0.L.{i}.{i + 1}", "members": [i, i + 1], "tv": v}
                for i, v in ((0, 0), (2, "1/128"))
            ],
        }
    ]
    return doc
