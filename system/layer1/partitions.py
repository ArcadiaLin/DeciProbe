from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import numpy as np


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


@dataclass(frozen=True)
class ResidualFrozenGroups:
    """Assemble non-overlapping frozen groups with at least `min_fresh` unresolved members in `ids`.

    Allows CPU replay of frozen S1/S2 groups after Wave-1 item-level S0 sampling has already
    resolved a subset of group members, while callers enforce partition containment so no
    group crosses a partition boundary.
    """

    min_fresh: int = 2

    def __post_init__(self):
        if self.min_fresh < 2:
            raise ValueError("min_fresh must be >= 2")

    def assemble(self, ids, groups):
        known = set(ids)
        used = set()
        for g in groups:
            if len(known.intersection(g.members)) >= self.min_fresh and used.isdisjoint(g.members):
                used.update(g.members)
                yield g


class SinglePartition:
    def partition(self, candidates, features, catalog):
        return {"all": tuple(c.candidate_id for c in candidates)}


class ActionBucketPartition:
    """Partition candidates by frozen group slice metadata in Catalog; residuals go to 'uncovered'."""

    def partition(self, candidates, features, catalog):
        by_cid = {}
        if catalog is not None:
            for gs in catalog.groups.values():
                for g in gs:
                    if g.bucket:
                        for cid in g.members:
                            by_cid.setdefault(cid, g.bucket)
        groups = defaultdict(list)
        for c in candidates:
            groups[by_cid.get(c.candidate_id, "uncovered")].append(c.candidate_id)
        return {b: tuple(ids) for b, ids in sorted(groups.items())}


@dataclass(frozen=True)
class QuantilePartition:
    feature: str = "bm25"
    bins: int = 4
    zero: bool = False
    edges: tuple[float, ...] | None = None
    merge: tuple[tuple[str, ...], ...] = ()

    def value(self, row):
        return row[self.feature]

    def _spec(self, values, catalog):
        if self.edges is not None:
            has_zero = self.zero and any(x <= 0 for x in values.values())
            return has_zero, tuple(self.edges)
        specs = getattr(catalog, "bucket_specs", None)
        if specs and (self.feature, self.zero, self.bins) in specs:
            return specs[self.feature, self.zero, self.bins]
        has_zero = self.zero and any(x <= 0 for x in values.values())
        positive = [x for x in values.values() if x > 0] if has_zero else list(values.values())
        n = self.bins - int(has_zero)
        q = list(np.quantile(positive, np.arange(1, n) / n)) if positive and n > 1 else []
        edges = tuple(sorted({*([0.0] if has_zero else ()), *map(float, q)}))
        return has_zero, edges

    def partition(self, candidates, features, catalog):
        values = {c.candidate_id: self.value(features[c.candidate_id]) for c in candidates}
        if self.bins <= int(self.zero) or not all(map(isfinite, values.values())):
            raise ValueError("invalid bins or data")
        has_zero, edges = self._spec(values, catalog)
        merge_map = {}
        for group in self.merge:
            label = "+".join(group)
            for b in group:
                merge_map[b] = label
                if b == "0" and has_zero:
                    merge_map["zero"] = label
        groups = defaultdict(list)
        for key, x in values.items():
            raw = "zero" if has_zero and x <= 0 else str(bisect_right(edges, x))
            groups[merge_map.get(raw, raw)].append(key)
        return {b: tuple(ids) for b, ids in sorted(groups.items())}


@dataclass(frozen=True)
class ZeroBucketPartition(QuantilePartition):
    zero: bool = True


@dataclass(frozen=True)
class LengthComplexityPartition(QuantilePartition):
    feature: str = "__length_complexity__"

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
