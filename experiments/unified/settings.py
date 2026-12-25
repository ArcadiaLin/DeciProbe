"""Public inputs and licensed calibration for the 27-query comparison."""

from __future__ import annotations

from dataclasses import dataclass

from system.execution.learning import cold_worlds, world_from_cal
from system.execution.pointwise import Settings, settings_from_catalog
from system.optimizer.planner import Knowledge, Optimizer
from system.physical.menu import Mapping, compile_query
from system.statistics.catalog import Catalog
from system.statistics.estimation import Training, train
from system.statistics.response import pairs

from .data import catalog, inventory, load, read
from .protocol import POOLS, ROOT


def transfer_map():
    """Rotate task names within (source, operator); otherwise rotate across sources.

    Source and target are chosen without opening scores, catalog statistics,
    test labels, text profiles, or a target calibration integer.
    """
    tasks = sorted((r for r in inventory() if r["split"] == "cal"), key=lambda x: x["task"])
    result = {}
    for t in tasks:
        same = [r for r in tasks if r["op"] == t["op"] and r["source"] == t["source"]]
        if len(same) > 1:
            result[t["task"]] = same[(same.index(t) + 1) % len(same)]["task"]
        else:
            # Singleton sources rotate among one another, in the same operator.
            single = [
                r
                for r in tasks
                if r["op"] == t["op"]
                and sum(x["op"] == r["op"] and x["source"] == r["source"] for x in tasks) == 1
            ]
            if len(single) < 2:
                single = [r for r in tasks if r["op"] == t["op"]]
            result[t["task"]] = single[(single.index(t) + 1) % len(single)]["task"]
    if any(k == v for k, v in result.items()):
        raise ValueError("transfer must withhold the target")
    return result


def layout(data):
    if data.menu.groups is None:
        return None
    g = read(
        "groups",
        data.info["task"],
        data.info["split"],
        scheme="single",
        has_observation=True,
        requires_bge=False,
    )
    if tuple(g["gid"].to_pylist()) != data.menu.groups.ids:
        raise ValueError("misaligned native groups")
    return g["requested_k"].to_numpy()


def bind(case, data):
    return case.contract(data.info, data.menu.n, data.basis)


@dataclass
class Prior:
    source: str
    knowledge: Knowledge


class Calibration:
    """Host fits whole calibrated models, passing no raw training panel to a policy."""

    def __init__(self, task):
        d = self.data = load(task, "cal", reductions=True)
        self.layout = layout(d)
        self.catalog = Catalog.load(ROOT / "metadata/catalog" / f"{task}.json")
        self.training = Training(
            d.info["split"], d.menu, catalog(task), d.backend.s0, d.backend.groups
        )
        self.task = task
        original = world_from_cal(
            "catalog", 6, d.menu, self.training.mapping, d.backend.s0, split="cal", smoothing=1.0
        )
        self.worlds = (original, *cold_worlds(d.menu, self.training.mapping))
        self.cache = {}

    def forecast(self, case):
        p = compile_query(bind(case, self.data))
        key = (p.query.A, p.query.F, p.contract.evidence, p.minimize, p.may_close)
        if key not in self.cache:
            self.cache[key] = Prior(
                self.task,
                Knowledge(
                    self.training.mapping,
                    settings_from_catalog(p, self.data.menu, self.catalog),
                    train(p, self.training),
                    pairs(self.training, p),
                    self.worlds,
                    self.task + "/cal",
                ),
            )
        return self.cache[key]


def optimizer(case, data, mask, prior, group_layout):
    menu = data.menu.restrict(POOLS[mask])
    if case.environment == "cold":
        if prior is not None:
            raise ValueError("cold start cannot consume a learned catalog")
        mapping = Mapping(3, {t: (1.0, 0.0) for t in menu.tiers if t != 3})
        knowledge = Knowledge(
            mapping, Settings(prior=0.5), worlds=cold_worlds(menu, mapping), source="explicit_grid"
        )
    else:
        expected = data.info["task"]
        if case.environment == "transfer" and data.info["split"] == "test":
            expected = transfer_map()[expected]
        if prior is None or prior.source != expected:
            raise ValueError("wrong statistical source")
        knowledge = prior.knowledge
    return Optimizer(bind(case, data), menu, knowledge, layout=group_layout)


class Dispatch:
    """Independent online read boundary. Audit and labels never enter this call."""

    def __init__(self, backend, tiers):
        self._backend = backend
        self.allowed = set(tiers)
        self.reads = []

    def __call__(self, tier, kind, indices):
        if tier not in self.allowed or kind not in ("S0", "S1", "S2"):
            raise ValueError("unauthorized request")
        self.reads.append((int(tier), kind, tuple(indices.tolist())))
        return self._backend(tier, kind, indices)

    def audit(self, output):
        if self.reads != [(w.tier, w.kind, w.ids) for w in output.waves]:
            raise ValueError("read order or payment mismatch")
