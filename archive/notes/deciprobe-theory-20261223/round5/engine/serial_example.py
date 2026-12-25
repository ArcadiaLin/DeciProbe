"""Synthetic serial-v1. The only interaction between the three stages is the shared bill."""

from dataclasses import dataclass
from itertools import product

from physical import Feedback

from .running import Receipt
from .wire import parse, sample


def serial_sample():
    doc = sample()
    q = doc["query"]
    q.update(k=None, min_score="1/2", monitor=[], coverage=[{"kind": "logical", "need": 5}])
    q["budget"].update(
        caps={"part": 0, "exec": 10, "tune": 0, "audit": 0}, pools=[], minimize=["exec"]
    )
    sections = []
    for j, rows in enumerate(
        (
            (("3/4", [0, 0], [0]), ("1/4", [1, 1], [1])),
            (
                ("5/8", [0, 0], [1, 0, 0, 0]),
                ("1/4", [1, 0], [0, 1, 0, 0]),
                ("1/8", [1, 1], [0, 0, 0, 1]),
            ),
            (("1/2", [0], [0]), ("1/4", [0], ["1/2"]), ("1/4", [1], ["1/2"])),
        )
    ):
        scope = "serial/group/" + str(j)
        section = sample()
        h, d = section["hypotheses"], section["device"]
        h["source"].update(name="synthetic-block", scope=scope)
        h["rows"] = []
        d["extra"] = []
        if j < 2:
            kind = "S" + str(j + 1)
            d["tiers"] = [1]
            d["layouts"] = [
                {
                    "side": "L",
                    "kind": kind,
                    "tier": 1,
                    "width": 2,
                    "gates": [["1/2", "1/2"]],
                    "fresh": True,
                }
            ]
            d["rates"] = {"S0.1": [2], kind + ".1": [1]}
            signal = kind + ".1.L.0.1"
        else:
            d.update(tiers=[0, 1], rates={"S0.0": [1], "S0.1": [3]})
            signal = "S0.0.0"
        for mass, truth, raw in rows:
            reads = {"S0.1." + str(i): [v] for i, v in enumerate(truth)}
            reads[signal] = raw
            h["rows"].append({"mass": [mass], "truth": truth, "reads": reads})
        sections.append({"end": (2, 4, 5)[j], "identity": scope, "device": d, "hypotheses": h})
    sections[-1]["library"] = {"bands": [[0, 1, ["1/4", "3/4"]]]}
    return {
        "schema": "serial-v1",
        "domain": {
            "identity": "serial",
            "op": "join",
            "items": [[str(i // 2), str(i)] for i in range(5)],
        },
        "reference": {**doc["reference"], "tier": 1},
        "query": q,
        "independence": "synthetic product support over the three local laws",
        "sections": sections,
        "target": {"objective": "expected-exec", "epsilon": "1/16", "randomize": True},
        "work": {"states": 256, "profiles": 1024, "calls": 32},
    }


@dataclass(frozen=True)
class Example:
    task: object
    rows: tuple
    title: str = "全覆盖跨组择时"

    def play(self, report, index, *, randbelow=None):
        if report.result.task is not self.task or index < 0:
            raise ValueError("wrong serial example")
        rows = self.rows[index]

        def observe(ticket):
            data = rows[ticket.stage].reads
            return Receipt(ticket, Feedback(tuple(data[k] for k in ticket.wave.keys), ticket.due))

        return report.execute(observe, randbelow=randbelow)


def serial():
    task, _ = parse(serial_sample())
    return Example(task, tuple(product(*(p.model.rows for p in task.sections))))


def linked_sample():
    """Two already-qualified items and a later, purely informative signal."""
    from fractions import Fraction as F

    doc = sample()
    q = doc["query"]
    q.update(
        k=1, min_score="1/2", monitor=[], coverage=[{"kind": "direct", "need": 2, "scope": [0, 1]}]
    )
    q["budget"].update(
        caps={"part": 0, "exec": 3, "tune": 0, "audit": 0}, pools=[], minimize=["exec"]
    )
    sections = []
    for i, scope in enumerate(("pair", "signal")):
        sect = sample()
        h, d = sect["hypotheses"], sect["device"]
        h["source"].update(scope=scope, name="synthetic-regimes")
        h["rows"] = []
        if i == 0:
            d.update(extra=[], rates={"S0.0": [1]})
            for informative, a, b in product((False, True), (0, 1), (0, 1)):
                pa = F(3, 4) if a else F(1, 4)
                rates = (F(1), F(1, 3)) if informative else (F(2, 3),) * 2
                mass = [str(pa * (p if b else 1 - p) / 2) for p in rates]
                h["rows"].append(
                    {
                        "mass": mass,
                        "truth": [a, b],
                        "reads": {"S0.0.0": ["3/4"], "S0.0.1": ["2/3" if informative else "1/2"]},
                    }
                )
        else:
            d.update(
                tiers=[], extra=[{"key": "signal", "kind": "S4", "ids": [0]}], rates={"signal": [1]}
            )
            for z in (0, 1):
                h["rows"].append({"mass": [1 - z, z], "truth": [0], "reads": {"signal": [z]}})
        sections.append({"end": 2 + i, "identity": scope, "device": d, "hypotheses": h})
    return {
        "schema": "linked-v1",
        "domain": {"identity": "recall", "op": "filter", "items": [["A"], ["B"], ["C"]]},
        "reference": {**doc["reference"], "tier": 1},
        "query": q,
        "labels": ["left", "right"],
        "order": "fixed",
        "independence": "independent local outcomes conditional on one shared regime, Cartesian hard support",
        "sections": sections,
        "target": {
            "priorities": ["utility", "cost"],
            "risk": "weighted",
            "prior": ["1/2", "1/2"],
            "randomize": False,
        },
        "work": {"states": 512, "profiles": 4096, "calls": 64},
    }


def recall():
    task, _ = parse(linked_sample())
    return Example(
        task, tuple(product(*(s.model.rows for s in task.sections))), "后段信号与前段候补"
    )
