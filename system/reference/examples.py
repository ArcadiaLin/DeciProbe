"""Synthetic menus, finite laws and separately supplied private replay responses."""

from __future__ import annotations

from itertools import product

from system.contract.query import Budgets, QueryContract, ReferenceProtocol
from system.dm.backends.replay import ReplayBackend
from system.dm.records import ActionSpec, Candidate, Observation, ReplayBundle

from .model import Task
from .planner import Law, World
from .programs import Program, fixed
from .session import Session

REF = ReferenceProtocol(protocol="synthetic-binary-v1")
LOW = "tdec_0p8b"


def direct(cid: str, cost: float, tier: str = REF.tier) -> ActionSpec:
    key = ("ref:" if tier == REF.tier else "low:") + cid
    return ActionSpec(key, "S0", tier, (cid,), 10, cost, fingerprint=f"{REF.protocol}/{tier}/{cid}")


def binary(key: str, p: float) -> Observation:
    return Observation(key, (1 - p, p))


def backend(task: Task, responses: tuple[Observation, ...]) -> ReplayBackend:
    candidates = tuple(Candidate(cid) for cid in task.domain)
    return ReplayBackend(ReplayBundle(candidates, task.actions, responses))


def choice(
    *, loss: float = 1, limit: int = 1, reference_only: bool = False, x: int = 1, y: int = 0
) -> Session:
    """First pay for x at the low tier. One reference call remains."""
    query = QueryContract(limit=limit, l_fp=loss, budgets=Budgets(exec=3), reference=REF)
    menu = (direct("x", 1, LOW), direct("x", 2), direct("y", 2))
    task = Task(query, ("x", "y"), menu, reference_only=reference_only)

    def responses(a, b):
        return (binary("low:x", 0.7), binary("ref:x", a), binary("ref:y", b))

    law = Law(
        "independent",
        tuple(World(7 if a else 3, responses(a, b)) for a, b in product(range(2), repeat=2)),
    )
    base = Program("confirm-x", ("low:x", "ref:x"))
    return Session(task, backend(task, responses(x, y)), base, (law,))


def feedback(
    *, protect: bool = False, limit: int = 2, x: int = 1, y: int = 0, z: int = 1
) -> Session:
    """A shared production observation changes the distribution of another candidate."""
    query = QueryContract(limit=limit, budgets=Budgets(exec=2), reference=REF)
    ids = ("x", "y", "z")
    task = Task(
        query,
        ids,
        tuple(direct(c, 1) for c in ids),
        reference_only=True,
        risk="protected" if protect else "expected",
    )

    def responses(a, b, c):
        return (binary("ref:x", a), binary("ref:y", b), binary("ref:z", c))

    def law(name, hit_tenths):
        worlds = []
        for a, b, c in product(range(2), repeat=3):
            p = hit_tenths if a else 1
            mass = (3 if b else 2) * (p if c else 10 - p)
            worlds.append(World(mass, responses(a, b, c)))
        return Law(name, tuple(worlds))

    laws = (law("nominal", 9), law("adverse", 3))
    return Session(task, backend(task, responses(x, y, z)), fixed(task), laws)


def coverage(*, budget: float = 10, direct_only: bool = False, opened: bool = False) -> Session:
    """An ideal group gate can close cheaply but must be able to pay for full expansion."""
    query = QueryContract(budgets=Budgets(exec=budget), epsilon_ref=0, reference=REF)
    group = ActionSpec(
        "s1:xy", "S1", REF.tier, ("x", "y"), 15, 2, "xy", 2, fingerprint="synthetic-s1-v1/xy"
    )
    task = Task(
        query,
        ("x", "y"),
        (direct("x", 4), direct("y", 4), group),
        coverage="direct" if direct_only else "logical",
        reference_only=True,
    )

    def responses(open_bit):
        return (binary("ref:x", open_bit), binary("ref:y", 0), binary(group.key, open_bit))

    law = Law("ideal", (World(3, responses(0)), World(1, responses(1))))
    return Session(task, backend(task, responses(int(opened))), fixed(task), (law,))
