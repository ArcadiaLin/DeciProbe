from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Protocol


class Partitioner(Protocol):
    def partition(self, candidates, features, catalog) -> dict[str, tuple[str, ...]]: ...


class GroupAssembler(Protocol):
    def assemble(self, ids, groups): ...


class FrozenGroups:
    def assemble(self, ids, groups):
        # A partition boundary cannot truncate or change an observed group.
        known = set(ids)
        used = set()
        for g in groups:
            if known.issuperset(g.members) and used.isdisjoint(g.members):
                used.update(g.members)
                yield g


class SinglePartition:
    def partition(self, candidates, features, catalog):
        return {"all": tuple(c.candidate_id for c in candidates)}


@dataclass(frozen=True)
class QuantilePartition:
    feature: str = "bm25"
    bins: int = 4
    zero: bool = False

    def value(self, row):
        return row[self.feature]

    def partition(self, candidates, features, catalog):
        values = {c.candidate_id: self.value(features[c.candidate_id]) for c in candidates}
        if self.bins <= int(self.zero) or not all(map(isfinite, values.values())):
            raise ValueError("invalid bins or data")
        nonzero = sorted(x for x in values.values() if not self.zero or x != 0)
        n = self.bins - int(self.zero)
        edges = [nonzero[len(nonzero) * i // n] for i in range(1, n)] if nonzero else []
        groups = defaultdict(list)
        for key, x in values.items():
            bucket = "zero" if self.zero and x == 0 else str(bisect_right(edges, x))
            groups[bucket].append(key)
        return {b: tuple(ids) for b, ids in sorted(groups.items())}


@dataclass(frozen=True)
class ZeroBucketPartition(QuantilePartition):
    zero: bool = True


class LengthComplexityPartition(QuantilePartition):
    def value(self, row):
        return row["total_char_len"] * (1 + row["constraint_cnt"])


@dataclass(frozen=True)
class SparseClusterPartition:
    feature: str = "bm25"
    threshold: float = 0.0

    def partition(self, candidates, features, catalog):
        groups = defaultdict(list)
        for c in candidates:
            key = c.candidate_id
            x = features[key][self.feature]
            groups["low" if x <= self.threshold else "other"].append(key)
        return {b: tuple(ids) for b, ids in groups.items()}
