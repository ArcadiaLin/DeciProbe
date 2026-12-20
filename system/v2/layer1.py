"""Layer 1: candidate partitions, initial uniform sample and per-bucket statistics (§2.2).

Partitions never delete candidates: every candidate lives in exactly one bucket. The initial
sample is a seeded uniform permutation prefix of size m_0 = min{N', 64, max(16, floor(0.02 N'))}.
Bucket selectivity is shrunk toward the sample mean with κ effective samples. Scan direction
inside a bucket follows the proxy unless the sample gives sufficient negative evidence.
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import erf, exp, floor, isfinite, sqrt
from math import pi as pi_const

import numpy as np


def m0_size(n: int, cap: int = 64, floor_n: int = 16, frac: float = 0.02) -> int:
    """m_0 = min{N', 64, max(16, floor(0.02 N'))}."""
    return int(min(n, cap, max(floor_n, floor(frac * n))))


def shrunk_selectivity(kappa: float, p_bar: float, sample_ps) -> float:
    """π̂_b = (κ p̄ + Σ_{i∈S_b} p̂_i) / (κ + |S_b|)."""
    ps = list(sample_ps)
    return (kappa * p_bar + sum(ps)) / (kappa + len(ps))


@dataclass(frozen=True)
class Scheme:
    """A partition scheme over one proxy feature (None for the single bucket)."""

    name: str
    feature: str | None = None
    zero: bool = False
    edges: tuple[float, ...] = ()
    paid: bool = False

    def bucket_of(self, value: float | None) -> str:
        if self.feature is None:
            return "all"
        if value is None or not isfinite(value):
            return "missing"
        if self.zero and value <= 0:
            return "zero"
        return f"b{bisect_right(self.edges, value)}"

    def assign(self, cids, values: dict[str, float]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for c in cids:
            out[self.bucket_of(values.get(c))].append(c)
        return dict(sorted(out.items()))


def schemes_from_specs(bucket_specs: dict[str, dict], names, paid_features=("bge_m3_cos",)) -> list[Scheme]:
    """Resolve configured scheme names ('single' or E16 bucket-definition names)."""
    out = []
    for n in names:
        if n == "single":
            out.append(Scheme("single"))
            continue
        spec = bucket_specs.get(n)
        if spec is None:
            continue  # unavailable for this task (e.g. no keyword definition)
        out.append(
            Scheme(n, spec["feature"], bool(spec["zero"]), tuple(spec["edges"]), spec["feature"] in paid_features)
        )
    if not any(s.feature is None for s in out):
        out.insert(0, Scheme("single"))
    return out


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(float)
    c = np.corrcoef(rx, ry)[0, 1]
    return 0.0 if not isfinite(c) else float(c)


def direction(xs, ps, z_crit: float = 1.2816) -> tuple[int, float]:
    """+1 (descending proxy) unless the negative rank correlation is significant: z = ρ √(n-1)."""
    rho = spearman(xs, ps)
    z = rho * sqrt(max(0, len(xs) - 1))
    return (-1 if z < -z_crit else 1), rho


@dataclass
class StructOnline:
    """Online statistics for one (bucket, kind, tier, k) reduction (§2.2 结构回退与成本)."""

    branches: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    n_groups: int = 0
    realized_cost: float = 0.0
    direct_equiv: float = 0.0
    paired_closed: int = 0
    paired_closed_pos: int = 0
    paired_n: int = 0
    disagreements: int = 0
    exited: bool = False
    exit_reason: str = ""


@dataclass
class Bucket:
    name: str
    members: tuple[str, ...]
    order: list[str] = field(default_factory=list)
    ptr: int = 0
    pi_rand: float = 0.2
    n_sample: int = 0
    sample_sum: float = 0.0
    direction: int = 1
    rho: float = 0.0
    recent: deque = field(default_factory=lambda: deque(maxlen=64))  # directed scan IDs
    scanned_p: dict[str, float] = field(default_factory=dict)
    scanned_sum: float = 0.0
    scanned_n: int = 0
    closed_p: dict[str, float] = field(default_factory=dict)
    closed_sum: float = 0.0
    cost_sum: dict[str, float] = field(default_factory=dict)
    pos: dict = field(default_factory=dict)
    costs: dict = field(default_factory=dict)  # tier -> np.ndarray aligned with members
    avail: np.ndarray | None = None
    n_rem: int = 0
    structs: dict[tuple[str, str, int], StructOnline] = field(default_factory=dict)
    closed: list[str] = field(default_factory=list)
    random_order: bool = True
    random_ids: set = field(default_factory=set)
    kappa: float = 8.0

    def remainder_pi(self, floor_pi: float = 1e-4) -> float:
        """Selectivity of the not-yet-judged remainder, based on the uniform draws.

        The bucket total T ~ N(π̂ N_b, N_b π̂(1-π̂) + N_b² Var(π)) with Var(π) from the Beta
        posterior of the random draws; directed scans have already found F = Σ p̂ (scan + sample).
        π_rem = E[(T - F)_+] / n_rem never collapses abruptly when the scan front-loads positives.
        """
        n_b = len(self.members)
        if self.avail is not None:
            rem_n = max(1, self.n_rem)
        else:
            rem_n = max(1, n_b - self.scanned_n - self.n_sample - len(self.closed_p))
        if self.random_order:
            return min(1 - floor_pi, max(floor_pi, self.pi_rand))
        p = min(1 - 1e-6, max(1e-6, self.pi_rand))
        a = self.kappa * p + self.sample_sum
        b = self.kappa * (1 - p) + max(0.0, self.n_sample - self.sample_sum)
        var_pi = a * b / ((a + b) ** 2 * (a + b + 1))
        mean_t = p * n_b
        sd_t = sqrt(n_b * p * (1 - p) + n_b * n_b * var_pi)
        found = self.scanned_sum + self.sample_sum + self.closed_sum
        d = (mean_t - found) / max(sd_t, 1e-9)
        phi = exp(-0.5 * d * d) / sqrt(2 * pi_const)
        Phi = 0.5 * (1 + erf(d / sqrt(2)))
        rem = sd_t * phi + (mean_t - found) * Phi
        return min(1 - floor_pi, max(floor_pi, rem / rem_n))

    def local_pi(self, kappa_local: float, floor_pi: float = 1e-4) -> float:
        """Local selectivity for the next segment (§2.2 执行中的更新).

        The remainder estimate (uniform draws) is blended with the recent window of a directed scan
        with κ_local weight; random-order buckets use the uniform estimate directly.
        """
        pi_rem = self.remainder_pi(floor_pi)
        if not self.recent or self.random_order:
            return pi_rem
        r = len(self.recent)
        pi_recent = sum(self.scanned_p[c] for c in self.recent) / r
        return (kappa_local * pi_rem + r * pi_recent) / (kappa_local + r)


def seeded_permutation(cids, seed: int) -> list[str]:
    order = sorted(cids)
    random.Random(seed).shuffle(order)
    return order
