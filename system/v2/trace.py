"""Run records of System V2: wave traces, final decisions and the outcome object.

Wave records are plain JSON-compatible dicts so that the independent audit (audit.py) can
re-check them without importing controller code.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from hashlib import sha256
from math import inf, isfinite
from pathlib import Path

import numpy as np


def settled_by_unit(ledger: dict, budgets: dict) -> dict[str, float]:
    units = dict(budgets["units"])
    costs = {}
    for account, balance in ledger.items():
        unit = units[account]
        costs[unit] = costs.get(unit, 0.0) + balance["settled"]
    return costs


def _clean(x):
    if x is None or type(x) in (str, int, bool):
        return x
    if type(x) is float and isfinite(x):
        return x
    if isinstance(x, np.ndarray):
        x = x.tolist()
    elif isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        if x == inf:
            return "inf"
        if x == -inf:
            return "-inf"
        if not isfinite(x):
            return None
        return x
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple | set):
        return [_clean(v) for v in (sorted(x) if isinstance(x, set) else x)]
    return x


@dataclass
class RunResult:
    returned: tuple[str, ...]
    decisions: dict[str, dict]
    waves: list[dict]
    ledger: dict
    by_purpose: dict[str, float]
    overruns: list
    stop_reason: str
    predicted: dict
    unfulfilled: list
    unverified: dict[str, str]
    provenance: dict
    config: dict
    certificate: dict | None = None
    extra_used: float = 0.0
    cpu_seconds: float = 0.0
    stats: dict = field(default_factory=dict)

    @property
    def exec_cost(self) -> float:
        return self.ledger["exec"]["settled"]

    @property
    def cost_by_unit(self) -> dict[str, float]:
        return settled_by_unit(self.ledger, self.config["contract"]["budgets"])

    @property
    def total_cost(self) -> float | None:
        costs = self.cost_by_unit
        return next(iter(costs.values())) if len(costs) == 1 else None

    def to_json(self) -> dict:
        return _clean(
            {
                "returned": list(self.returned),
                "decisions": self.decisions,
                "waves": self.waves,
                "ledger": self.ledger,
                "by_purpose": self.by_purpose,
                "overruns": self.overruns,
                "stop_reason": self.stop_reason,
                "predicted": self.predicted,
                "unfulfilled": self.unfulfilled,
                "unverified": self.unverified,
                "provenance": self.provenance,
                "config": self.config,
                "certificate": self.certificate,
                "extra_used": self.extra_used,
                "cpu_seconds": self.cpu_seconds,
                "stats": self.stats,
            }
        )

    def digest(self) -> str:
        doc = self.to_json()
        doc.pop("cpu_seconds", None)
        return sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def export(result: RunResult, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result.to_json(), sort_keys=True).encode()
    if p.suffix == ".gz":
        p.write_bytes(gzip.compress(data))
    else:
        p.write_bytes(data)
    return p


def load(path) -> dict:
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)
