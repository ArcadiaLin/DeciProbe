"""Shared, frozen A/B/C development protocol. No task-specific plan routing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from system.contract.compiler import Contract
from system.contract.query import Budgets, Pool, QueryContract, ReferenceProtocol

ROOT = Path("runs/main4/portable-a-v1/bundle")
INVENTORY = "5b4dca87992b752d306fd1cb111647b52c65fa5b0dff63b801368bb318738f4c"
SNAPSHOT = "89161660caed0c911d601bfb528ab0c7581c42d3c3561c421708d1da6315ad79"
SURFACE = Path("runs/calibration/hardware-cost-surface-v2")
PRICING = "d95f0667682313874db27be654c056f407116986b18e5ca3cdd25b79ea756e64"
TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
NAMES = ("0.8B", "2B", "4B", "9B")
POOLS = {
    "all": (0, 1, 2, 3),
    "08_9": (0, 3),
    "2_9": (1, 3),
    "08_4": (0, 2),
    "08_2_9": (0, 1, 3),
}
COMPARE = tuple(k for k, v in POOLS.items() if len(v) != 3)
SEEDS = tuple(range(20261211, 20261216))
K = {"go_grief": 10, "movie_opposite": 10, "movie_same": 10, "enron_pipeline": 20}
PROTOCOL = ReferenceProtocol()
NS = 10**9


@dataclass(frozen=True)
class Case:
    name: str
    percent: int
    fp: int = 1
    limited: bool = False
    coverage: str = "best_effort"
    epsilon_pct: int | None = None
    environment: str = "cal"

    @property
    def key(self) -> str:
        return f"{self.name}-{self.percent}"

    @property
    def minimize(self) -> bool:
        return self.coverage != "best_effort"

    def contract(self, info, n: int, basis: tuple[int, ...]) -> Contract:
        # The two nominal prices are environment constants, even without online 0.8B or 9B.
        total = basis[3 if self.minimize else 0] * self.percent // 100
        budget = Budgets(exec=total / NS)
        if self.environment != "cal":
            budget = Budgets(
                exec=total / NS,
                tune=(total // 20) / NS,
                pools=(Pool("local", ("exec", "tune"), total / NS),),
            )
        q = QueryContract(
            op=info["op"],
            self_join=info["task"] in ("movie_same", "movie_opposite"),
            limit=K.get(info["task"], 100) if self.limited else None,
            l_fp=self.fp,
            epsilon_ref=None if self.epsilon_pct is None else n * self.epsilon_pct / 100,
            reference=PROTOCOL,
            budgets=budget,
        )
        return Contract(
            q,
            self.coverage,
            objective=("min_cost_under_quality" if self.minimize else "max_utility_under_budget"),
        )


SURFACES = tuple(
    c
    for pct in (15, 30, 60)
    for c in (Case("bal", pct), Case("hp", pct, fp=5), Case("limit", pct, limited=True))
) + tuple(Case("epsilon", pct, coverage="direct_full", epsilon_pct=2) for pct in (60, 100, 150))
MAIN = (
    Case("logical", 150, coverage="logical_full", epsilon_pct=2),
    Case("direct", 150, coverage="direct_full", epsilon_pct=2),
    Case("bal", 30),
    Case("joint", 30, fp=5, epsilon_pct=20),
    Case("limit", 30, limited=True),
    Case("transfer", 30, environment="transfer"),
    Case("cold", 30, environment="cold"),
)
