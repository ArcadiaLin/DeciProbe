"""Rank entire policies with a single rule across objectives and families."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import fmean


@dataclass(frozen=True)
class Estimate:
    """Per-row cost and loss, whole-query utility and calibrated per-seed vectors."""

    utilities: tuple[float, ...]
    fees: tuple[float, ...]
    losses: tuple[float, ...]
    source: str

    def __post_init__(self):
        n = len(self.utilities)
        if (
            not n
            or n != len(self.fees)
            or n != len(self.losses)
            or not self.source
            or not all(map(isfinite, self.utilities + self.fees + self.losses))
            or min(self.losses + self.fees) < 0
        ):
            raise ValueError("unusable estimate")

    @property
    def utility(self):
        return fmean(self.utilities)

    @property
    def fee(self):
        return fmean(self.fees)

    @property
    def loss(self):
        return fmean(self.losses)


def calibration(records, seeds):
    """Use all registered permutations. Failed paths cannot simply disappear."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("ordered unique seeds required")
    groups = {}
    for r in records:
        if r["split"] != "cal" or r["seed"] not in seeds or r.get("gold") is not None:
            raise ValueError("only calibration evidence can rank policies")
        g = groups.setdefault(r["program"], {})
        if r["seed"] in g:
            raise ValueError("duplicate calibration trajectory")
        g[r["seed"]] = r
    estimates = {}
    for name, g in groups.items():
        if set(g) != set(seeds):
            raise ValueError("missing seed")
        rows = [g[i] for i in seeds]
        if any(r["status"] != "frozen" for r in rows):
            continue
        if any(not r["verified"] or r["spent"] > r["cap"] for r in rows):
            raise ValueError("invalid qualification trajectory")
        estimates[name] = Estimate(
            tuple(r["ref"]["u"] for r in rows),
            tuple(r["spent"] / r["n"] for r in rows),
            tuple(r["ref"]["loss"] / r["n"] for r in rows),
            "cal",
        )
    return estimates


@dataclass(frozen=True)
class Decision:
    baseline: str | None
    selected: str | None
    families: dict[str, str]
    blocked: dict[str, str]
    forecasts: dict[str, float]
    status: str


def choose(problem, n, programs, estimates, excluded):
    """Empirical qualification is neither a confidence bound nor an oracle."""
    blocked = dict(excluded)
    forecasts = {}
    qualified = []

    def rank(p):
        e = estimates[p.name]
        primary, secondary = (e.fee, -e.utility) if problem.minimize else (-e.utility, e.fee)
        return (primary, secondary, not p.baseline, p.name)

    for p in programs:
        if p.name in blocked:
            continue
        e = estimates.get(p.name)
        if e is None:
            blocked[p.name] = "missing policy estimate"
            continue
        if problem.query.has_floor:
            if e.source == "prior_increment_only":
                blocked[p.name] = "no absolute reference loss forecast"
                continue
            forecasts[p.name] = e.loss * n
            if problem.margin(e.loss * n) < -1e-12:
                blocked[p.name] = "predicted loss above tolerance"
                continue
            forecasts[p.name] = min(e.loss * n, problem.query.epsilon_ref)
        qualified.append(p)
    qualified.sort(key=rank)
    families = {}
    for p in qualified:
        families.setdefault(p.family, p.name)
    base = next((p.name for p in qualified if p.baseline), None)
    selected = None
    for p in qualified:
        if problem.contract.risk == "protected" and p.name != base:
            if base is None:
                blocked[p.name] = "missing comparator"
                continue
            a, b = estimates[p.name], estimates[base]
            x, y = (a.fees, b.fees) if problem.minimize else (b.utilities, a.utilities)
            if (
                len(x) != len(y)
                or a.source != b.source
                or any(i > j for i, j in zip(x, y, strict=True))
            ):
                blocked[p.name] = "no paired calibration protection"
                continue
        if selected is None:
            selected = p.name
    status = "selected" if selected else "unresolved"
    return Decision(base, selected, families, blocked, forecasts, status)
