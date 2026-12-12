from collections import defaultdict
from dataclasses import dataclass, field
from math import inf

from ..contracts import ActionSpec, Decision


@dataclass
class ControllerState:
    candidates: dict
    partitions: dict
    available: float = inf
    assembler: object = None
    score_view: object = None
    estimator: object = None
    s1_gate: object = None
    s2_gate: object = None
    feasibility: object = None
    decisions: dict[str, Decision] = field(default_factory=dict)
    pending: dict[str, ActionSpec] = field(default_factory=dict)
    parents: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    dependents: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    returned: tuple[str, ...] = ()
    wave: int = 0
    memory: dict = field(default_factory=dict)
    updates: dict[str, Decision] = field(default_factory=dict)
    fallbacks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    requested: set[str] = field(default_factory=set)
    approved: bool | None = None
    unfulfilled: list = field(default_factory=list)
    unverified: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        covered = [x for ids in self.partitions.values() for x in ids]
        if set(covered) != self.candidates.keys() or len(covered) != len(self.candidates):
            raise ValueError("partition must be disjoint and exhaustive")
        self.decisions = {
            cid: Decision(cid, c.prior, "prior", ()) for cid, c in self.candidates.items()
        }

    def update(self, d):
        cid = d.candidate_id
        for old_key in self.parents.pop(cid, ()):
            self.dependents[old_key].discard(cid)
        self.decisions[cid] = d
        self.updates[cid] = d
        for key in d.dependencies:
            self.parents[cid].add(key)
            self.dependents[key].add(cid)

    def verify(self, action, parent):
        self.pending[action.key] = action
        self.parents[action.key].add(parent)
        self.dependents[parent].add(action.key)

    def pop_pending(self, action_key):
        self.pending.pop(action_key, None)
        parents = self.parents.pop(action_key, ())
        for parent in parents:
            self.dependents[parent].discard(action_key)
        return tuple(sorted(parents))

    def affected(self, key):
        seen = set()
        stack = [key]
        while stack:
            k = stack.pop()
            if k not in seen:
                seen.add(k)
                stack.extend(self.dependents.get(k, ()))
        return seen & self.candidates.keys()
