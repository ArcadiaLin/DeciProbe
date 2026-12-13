from collections import defaultdict
from dataclasses import dataclass, field
from math import inf, isfinite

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
    pending_priors: dict[str, float] = field(default_factory=dict)
    queued_auxiliary: list[tuple[str, float]] = field(default_factory=list)
    queued_sample_reveals: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)

    def __post_init__(self):
        self._validate_partitions(self.partitions)
        self.decisions = {
            cid: Decision(cid, c.prior, "prior", ()) for cid, c in self.candidates.items()
        }
        self._epoch = 0

    def _validate_partitions(self, partitions: dict) -> None:
        covered = [x for ids in partitions.values() for x in ids]
        if set(covered) != self.candidates.keys() or len(covered) != len(self.candidates):
            raise ValueError("partition must be disjoint and exhaustive")

    def repartition(self, partitions: dict[str, tuple[str, ...]]) -> None:
        """Rebind candidate partitions online while preserving all paid decisions and dependencies."""
        normalized = {str(b): tuple(ids) for b, ids in partitions.items() if ids}
        self._validate_partitions(normalized)
        self.partitions = normalized
        self._epoch = getattr(self, "_epoch", 0) + 1

    def queue_auxiliary_charge(self, key: str, cost: float) -> None:
        if not key or not isfinite(cost) or cost < 0:
            raise ValueError(f"invalid auxiliary charge {key!r}={cost}")
        if any(k == key for k, _ in self.queued_auxiliary):
            return
        self.queued_auxiliary.append((str(key), float(cost)))

    def queue_feature_sample(
        self, feature: str, sample_ids: tuple[str, ...] | list[str], cost: float
    ) -> str:
        feat = str(feature)
        if not isfinite(cost) or cost < 0:
            raise ValueError(f"invalid sample feature charge {feat!r}={cost}")
        key = f"feature_sample:{feat}:w{self.wave}"
        new_cids = tuple(dict.fromkeys(map(str, sample_ids)))
        if key in self.queued_sample_reveals:
            _prev_feat, prev_cids = self.queued_sample_reveals[key]
            merged_cids = tuple(dict.fromkeys((*prev_cids, *new_cids)))
            self.queued_sample_reveals[key] = (feat, merged_cids)
            self.queued_auxiliary = [
                (k, float(c + cost) if k == key else c) for k, c in self.queued_auxiliary
            ]
        else:
            self.queue_auxiliary_charge(key, cost)
            self.queued_sample_reveals[key] = (feat, new_cids)
        return key

    def update(self, d):
        cid = d.candidate_id
        for old_key in self.parents.pop(cid, ()):
            self.dependents[old_key].discard(cid)
        self.decisions[cid] = d
        self.updates[cid] = d
        for key in d.dependencies:
            self.parents[cid].add(key)
            self.dependents[key].add(cid)
        self._epoch = getattr(self, "_epoch", 0) + 1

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
