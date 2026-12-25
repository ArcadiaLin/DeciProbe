"""Frozen per-query Catalog snapshot (系统描述 §2.1, §5.4).

A Catalog version is fixed at query start. It holds offline statistics expressed against the
unified reference protocol (default 9B pointwise judgment): per-tier Platt maps, first-judgment
signal distributions, cross-tier transition samples, selectivity priors, MAP priors, structure
gate statistics and cost-ratio priors. Online evidence never writes into this object; the next
version is produced only by offline maintenance (see ``maintenance.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from math import comb, isnan
from pathlib import Path

import numpy as np

CLASSES = (0, 1, 2)  # number of reference positives in a group: 0, 1, >=2

S1_BRANCHES = ("closed", "open")
S2_BRANCHES = ("close", "one", "expand")


def _arr(x) -> np.ndarray:
    return np.asarray(sorted(float(v) for v in x), dtype=float)


def frac_ge(sorted_arr: np.ndarray, tau: float) -> float:
    if len(sorted_arr) == 0:
        return float("nan")
    return 1.0 - float(np.searchsorted(sorted_arr, tau, side="left")) / len(sorted_arr)


def count_ge(sorted_arr: np.ndarray, tau: float) -> int:
    return int(len(sorted_arr) - np.searchsorted(sorted_arr, tau, side="left"))


def group_class_probs(pi: float, k: int) -> tuple[float, float, float]:
    p0 = (1 - pi) ** k
    p1 = k * pi * (1 - pi) ** (k - 1)
    return p0, p1, max(0.0, 1 - p0 - p1)


def member_class_probs(pi: float, k: int, y: int) -> tuple[float, float, float]:
    """P(group class | member label y) when the other k-1 members are i.i.d. Bernoulli(π)."""
    m = k - 1
    if y == 1:
        q1 = (1 - pi) ** m
        return 0.0, q1, 1 - q1
    q0 = (1 - pi) ** m
    q1 = m * pi * (1 - pi) ** (m - 1) if m >= 1 else 0.0
    return q0, q1, max(0.0, 1 - q0 - q1)


@dataclass
class StructureStats:
    """Conditional gate statistics of one reduction (kind, tier, k) against the reference.

    ``branch[c]`` gives branch probabilities given group class c; ``skip`` gives per (c, y)
    the number of members and the sorted same-tier calibrated scores of members the gate skipped
    (needed for r_y(τ) = P(direct admits ∧ reduction skips | Y=y)).
    """

    kind: str
    tier: str
    k: int
    n_groups: tuple[int, int, int]
    branch: dict[int, dict[str, float]]
    n_members: dict[tuple[int, int], int]
    skip_p: dict[tuple[int, int], np.ndarray]
    n_skip: dict[tuple[int, int], int] = field(default_factory=dict)
    risk_alpha: float = 1.0
    risk_beta: float = 1.0
    source_groups: int = 0

    @property
    def branches(self) -> tuple[str, ...]:
        return S1_BRANCHES if self.kind == "S1" else S2_BRANCHES

    def branch_probs(self, pi: float, k: int | None = None) -> dict[str, float]:
        k = self.k if k is None else k
        cp = group_class_probs(pi, k)
        out = {b: 0.0 for b in self.branches}
        for c, w in zip(CLASSES, cp, strict=True):
            for b in self.branches:
                out[b] += w * self.branch[c][b]
        return out

    def skip_rates(self, pi: float, y: int, tau: float | None, k: int | None = None) -> float:
        """P(skip [∧ same-tier p >= τ] | Y=y) mixed over the member class distribution."""
        k = self.k if k is None else k
        cp = member_class_probs(pi, k, y)
        tot = 0.0
        for c, w in zip(CLASSES, cp, strict=True):
            if w <= 0:
                continue
            n = self.n_members.get((c, y), 0)
            ns = self.n_skip.get((c, y), 0)
            arr = self.skip_p.get((c, y), np.empty(0))
            if n <= 0:
                n, ns, arr = self._pooled(y)
                if n <= 0:
                    continue
            if ns <= 0:
                continue
            frac = 1.0 if tau is None else frac_ge(arr, tau)
            tot += w * (ns / n) * (0.0 if isnan(frac) else frac)
        return tot

    def _pooled(self, y: int) -> tuple[int, int, np.ndarray]:
        n = sum(self.n_members.get((c, y), 0) for c in CLASSES)
        ns = sum(self.n_skip.get((c, y), 0) for c in CLASSES)
        arrs = [self.skip_p.get((c, y), np.empty(0)) for c in CLASSES]
        return n, ns, np.sort(np.concatenate(arrs)) if arrs else np.empty(0)

    def risk_mean(self) -> float:
        return self.risk_alpha / (self.risk_alpha + self.risk_beta)

    def to_json(self) -> dict:
        return {
            "kind": self.kind,
            "tier": self.tier,
            "k": self.k,
            "n_groups": list(self.n_groups),
            "branch": {str(c): v for c, v in self.branch.items()},
            "n_members": {f"{c},{y}": n for (c, y), n in self.n_members.items()},
            "skip_p": {
                f"{c},{y}": [round(float(v), 6) for v in a] for (c, y), a in self.skip_p.items()
            },
            "n_skip": {f"{c},{y}": n for (c, y), n in self.n_skip.items()},
            "risk_alpha": self.risk_alpha,
            "risk_beta": self.risk_beta,
            "source_groups": self.source_groups,
        }

    @classmethod
    def from_json(cls, d: dict) -> StructureStats:
        def ck(s):
            c, y = s.split(",")
            return int(c), int(y)

        return cls(
            d["kind"],
            d["tier"],
            int(d["k"]),
            tuple(d["n_groups"]),
            {int(c): v for c, v in d["branch"].items()},
            {ck(s): int(n) for s, n in d["n_members"].items()},
            {ck(s): _arr(a) for s, a in d["skip_p"].items()},
            {ck(s): int(n) for s, n in d.get("n_skip", {}).items()},
            float(d.get("risk_alpha", 1.0)),
            float(d.get("risk_beta", 1.0)),
            int(d.get("source_groups", 0)),
        )


@dataclass
class TransitionTable:
    """Offline paired low/high samples binned by the frozen-calibrated low-tier score."""

    edges: tuple[float, ...]
    hi: list[dict[int, np.ndarray]]  # per bin: y -> sorted calibrated high-tier scores
    pooled: dict[int, np.ndarray]

    def bin(self, p_lo: float) -> int:
        return int(
            min(len(self.edges) - 2, max(0, np.searchsorted(self.edges, p_lo, side="right") - 1))
        )

    def hi_accept(self, p_lo: float, y: int, tau: float, min_n: int = 5) -> float:
        arr = self.hi[self.bin(p_lo)].get(y, np.empty(0))
        if len(arr) < min_n:
            arr = self.pooled.get(y, np.empty(0))
        if len(arr) == 0:
            return float(y)  # no evidence: assume high tier agrees with the reference
        return frac_ge(arr, tau)

    def to_json(self) -> dict:
        return {
            "edges": list(self.edges),
            "hi": [
                {str(y): [round(float(v), 6) for v in a] for y, a in b.items()} for b in self.hi
            ],
            "pooled": {str(y): [round(float(v), 6) for v in a] for y, a in self.pooled.items()},
        }

    @classmethod
    def from_json(cls, d: dict) -> TransitionTable:
        return cls(
            tuple(d["edges"]),
            [{int(y): _arr(a) for y, a in b.items()} for b in d["hi"]],
            {int(y): _arr(a) for y, a in d["pooled"].items()},
        )


@dataclass
class Catalog:
    task: str
    reference: dict
    tiers: tuple[str, ...]
    platt: dict[str, tuple[float, float]]
    signal: dict[str, dict[int, np.ndarray]]
    transitions: dict[tuple[str, str], TransitionTable]
    selectivity_prior: float
    selectivity_n: int
    map_prior: dict[str, tuple[np.ndarray, np.ndarray]]
    structures: dict[tuple[str, str, int], StructureStats]
    gates: dict[str, float] = field(
        default_factory=lambda: {"theta_open": 0.5, "theta0": 0.9, "theta1": 0.95}
    )
    cost_ratio_prior: tuple[float, float] = (1.0, 0.05)
    bucket_specs: dict[str, dict] = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    parent: str | None = None
    notes: dict = field(default_factory=dict)
    version: str = ""

    def __post_init__(self):
        if not self.version:
            self.version = self.digest()

    def validate_sources(
        self, *, task=None, snapshot_version=None, models=None, require_sources=False
    ):
        if self.sources == ("cold_start",) and self.notes.get("cold_start"):
            return
        if task is not None and self.task != task:
            raise ValueError("catalog target task mismatch")
        if self.notes.get("split", "cal") != "cal" or (require_sources and not self.sources):
            raise ValueError("catalog requires cal provenance")
        version = self.notes.get("snapshot_version")
        if snapshot_version is not None and version != snapshot_version:
            raise ValueError("catalog snapshot version mismatch")
        for source in self.sources:
            parts = source.split(":")
            if len(parts) != 3 or parts[-1] != "cal":
                raise ValueError("catalog requires cal sources")
            if not version or parts[0] != version[:12]:
                raise ValueError("catalog source version mismatch")
            if parts[1].startswith("semceb_") and not self.task.startswith("semceb_"):
                raise ValueError("internal priors are excluded from external tasks")
        if models and self.sources:
            recorded = self.notes.get("models", {})
            if any(recorded.get(t) != model for t, model in models.items() if t in self.tiers):
                raise ValueError("catalog model identity mismatch")

    # -- lookups -----------------------------------------------------------------------------
    @property
    def ref_tier(self) -> str:
        return self.reference["tier"]

    def platt_ab(self, tier: str) -> tuple[float, float]:
        return self.platt.get(tier, (1.0, 0.0))

    def h1f1(self, tier: str, tau: float) -> tuple[float, float]:
        """h_{t,1}(τ) = P(p_t >= τ | Y=1), f_{t,1}(τ) = P(p_t >= τ | Y=0) on the binary signal."""
        if tier == self.ref_tier:
            return 1.0, 0.0
        s = self.signal.get(tier)
        if not s:
            return 0.85, 0.15
        h = frac_ge(s.get(1, np.empty(0)), tau)
        f = frac_ge(s.get(0, np.empty(0)), tau)
        return (0.85 if isnan(h) else h), (0.15 if isnan(f) else f)

    def hi_accept_bins(self, lo: str, hi: str, tau: float, centers) -> tuple:
        """Memoized hi-tier acceptance per low-score bin for y = 1 and y = 0 at boundary τ."""
        memo = self.__dict__.setdefault("_memo_hi", {})
        key = (lo, hi, round(tau, 12), tuple(centers))
        v = memo.get(key)
        if v is None:
            v = (
                tuple(self.hi_accept(lo, hi, c, 1, tau) for c in centers),
                tuple(self.hi_accept(lo, hi, c, 0, tau) for c in centers),
            )
            memo[key] = v
        return v

    def bin_masses(self, tier: str, edges) -> tuple:
        """Memoized P(bin | Y=y, tier) for the calibrated first-judgment score."""
        memo = self.__dict__.setdefault("_memo_mass", {})
        key = (tier, tuple(edges))
        v = memo.get(key)
        if v is None:
            s = self.signal.get(tier, {})
            out = []
            for y in (1, 0):
                a = s.get(y, np.empty(0))
                if len(a) == 0:
                    out.append(np.zeros(len(edges) - 1))
                    continue
                cnt = np.searchsorted(a, np.asarray(edges[1:]), side="left") - np.searchsorted(
                    a, np.asarray(edges[:-1]), side="left"
                )
                out.append(cnt / len(a))
            v = (out[0], out[1])
            memo[key] = v
        return v

    def transition_masses(self, lo, hi, p0, edges, min_n=5):
        """Conditional high-score histogram, pooling sparse low bins per class."""
        table = self.transitions.get((lo, hi))
        if table is None:
            return self.bin_masses(hi, edges)
        j = table.bin(p0)
        memo = self.__dict__.setdefault("_memo_transition", {})
        key = lo, hi, j, tuple(edges), min_n
        if key not in memo:
            rows = []
            for y in (1, 0):
                scores = table.hi[j].get(y, ())
                if len(scores) < min_n:
                    scores = table.pooled.get(y, ())
                rows.append(np.diff(np.searchsorted(scores, edges)) / max(1, len(scores)))
            memo[key] = tuple(rows)
        return memo[key]

    def hi_accept(self, lo: str, hi: str, p_lo_frozen: float, y: int, tau: float) -> float:
        if hi == self.ref_tier:
            return float(y)
        t = self.transitions.get((lo, hi))
        if t is None:
            h, f = self.h1f1(hi, tau)
            return h if y == 1 else f
        return t.hi_accept(p_lo_frozen, y, tau)

    def structure(self, kind: str, tier: str, k: int) -> StructureStats | None:
        return self.structures.get((kind, tier, k))

    # -- serialization -----------------------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "task": self.task,  # memo caches (_memo_*) are not serialized
            "reference": self.reference,
            "tiers": list(self.tiers),
            "platt": {t: list(v) for t, v in self.platt.items()},
            "signal": {
                t: {str(y): [round(float(v), 6) for v in a] for y, a in s.items()}
                for t, s in self.signal.items()
            },
            "transitions": {
                f"{lo}->{hi}": tb.to_json() for (lo, hi), tb in self.transitions.items()
            },
            "selectivity_prior": self.selectivity_prior,
            "selectivity_n": self.selectivity_n,
            "map_prior": {
                t: {"mean": [float(x) for x in m], "cov": [[float(x) for x in r] for r in c]}
                for t, (m, c) in self.map_prior.items()
            },
            "structures": {
                f"{k[0]}|{k[1]}|{k[2]}": s.to_json() for k, s in self.structures.items()
            },
            "gates": self.gates,
            "cost_ratio_prior": list(self.cost_ratio_prior),
            "bucket_specs": self.bucket_specs,
            "sources": list(self.sources),
            "parent": self.parent,
            "notes": self.notes,
        }

    def digest(self) -> str:
        return sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        doc = self.to_json() | {"version": self.version}
        p.write_text(json.dumps(doc, sort_keys=True) + "\n")
        return p

    @classmethod
    def from_json(cls, d: dict) -> Catalog:
        version = d.get("version", "")
        cat = cls(
            task=d["task"],
            reference=d["reference"],
            tiers=tuple(d["tiers"]),
            platt={t: (float(v[0]), float(v[1])) for t, v in d["platt"].items()},
            signal={t: {int(y): _arr(a) for y, a in s.items()} for t, s in d["signal"].items()},
            transitions={
                tuple(k.split("->")): TransitionTable.from_json(v)
                for k, v in d["transitions"].items()
            },
            selectivity_prior=float(d["selectivity_prior"]),
            selectivity_n=int(d["selectivity_n"]),
            map_prior={
                t: (np.asarray(v["mean"], float), np.asarray(v["cov"], float))
                for t, v in d["map_prior"].items()
            },
            structures={
                (k.split("|")[0], k.split("|")[1], int(k.split("|")[2])): StructureStats.from_json(
                    v
                )
                for k, v in d["structures"].items()
            },
            gates=dict(d.get("gates", {})),
            cost_ratio_prior=tuple(d.get("cost_ratio_prior", (1.0, 0.05))),
            bucket_specs=dict(d.get("bucket_specs", {})),
            sources=tuple(d.get("sources", ())),
            parent=d.get("parent"),
            notes=dict(d.get("notes", {})),
            version="pending",
        )
        cat.version = cat.digest()
        if version and version != cat.version:
            raise ValueError("catalog checksum mismatch")
        return cat

    @classmethod
    def load(cls, path) -> Catalog:
        return cls.from_json(json.loads(Path(path).read_text()))

    @classmethod
    def cold_start(cls, tiers, reference: dict, task: str = "cold") -> Catalog:
        """Label-free conservative configuration when no compatible statistics exist."""
        eye = np.eye(2) * 0.25
        return cls(
            task=task,
            reference=reference,
            tiers=tuple(tiers),
            platt={t: (1.0, 0.0) for t in tiers},
            signal={},
            transitions={},
            selectivity_prior=0.2,
            selectivity_n=0,
            map_prior={t: (np.zeros(2), eye.copy()) for t in tiers},
            structures={},
            sources=("cold_start",),
            notes={"cold_start": True},
        )


def binom(n: int, k: int) -> int:
    return comb(n, k)
