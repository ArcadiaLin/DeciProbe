"""Query-independent hardware cost surface for Decision Model primitives (paper §2.3).

Maps `(tier, kind, prompt_tokens, wave_size)` to predicted GPU card-seconds per request
from an offline A800 benchmark table (`surface.json`), with zero dependency on evaluation
task labels or test-slice execution logs.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, log
from pathlib import Path

DEFAULT_SURFACE_DIR = Path("runs/calibration/hardware-cost-surface-v1")


def _interp_1d(xs: tuple[float, ...], ys: tuple[float, ...], x: float, *, extrapolate_high: bool) -> float:
    n = len(xs)
    if n == 1:
        return ys[0]
    if x <= xs[0]:
        if x <= 0.0:
            return 0.0
        # Extrapolate toward (0, 0) only below the minimum measured token length,
        # preserving positive fixed overhead at xs[0] while keeping c(0) = 0.
        slope = (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-12)
        intercept = max(0.0, ys[0] - slope * xs[0])
        return max(1e-9, min(ys[0], intercept + slope * x))
    if x >= xs[-1]:
        if not extrapolate_high:
            return ys[-1]
        slope = max(0.0, (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-12))
        return ys[-1] + slope * (x - xs[-1])
    idx = bisect_right(xs, x) - 1
    idx = max(0, min(n - 2, idx))
    x0, x1 = xs[idx], xs[idx + 1]
    t = (x - x0) / max(x1 - x0, 1e-12)
    return ys[idx] * (1.0 - t) + ys[idx + 1] * t


@dataclass(frozen=True)
class TierCostTable:
    lengths: tuple[int, ...]
    waves: tuple[int, ...]
    # Shape: len(waves) x len(lengths), monotone non-decreasing in length (card-seconds / call).
    per_call_sec: tuple[tuple[float, ...], ...]
    choice_multiplier: float = 1.0
    context_limit: int = 32768

    def __post_init__(self):
        if not self.lengths or not self.waves:
            raise ValueError("empty length or wave grid")
        if len(self.per_call_sec) != len(self.waves):
            raise ValueError("wave row count mismatch")
        for row in self.per_call_sec:
            if len(row) != len(self.lengths) or any(not isfinite(v) or v <= 0 for v in row):
                raise ValueError("invalid per_call_sec grid values")
            for a, b in zip(row, row[1:]):
                if b + 1e-12 < a:
                    raise ValueError("per_call_sec must be non-decreasing in prompt_tokens")
        if not isfinite(self.choice_multiplier) or self.choice_multiplier <= 0:
            raise ValueError("invalid choice_multiplier")

    def estimate_call(self, kind: str, tokens: int, wave_size: int = 32) -> float:
        tok = int(tokens)
        if tok <= 0 or tok >= self.context_limit:
            return 0.0
        w = max(1, int(wave_size))
        xf = tuple(float(x) for x in self.lengths)
        lw_grid = tuple(log(float(wv)) for wv in self.waves)
        lw = log(float(w))
        if lw <= lw_grid[0]:
            base = _interp_1d(xf, self.per_call_sec[0], float(tok), extrapolate_high=True)
        elif lw >= lw_grid[-1]:
            base = _interp_1d(xf, self.per_call_sec[-1], float(tok), extrapolate_high=True)
        else:
            j = max(0, min(len(lw_grid) - 2, bisect_right(lw_grid, lw) - 1))
            t_w = (lw - lw_grid[j]) / max(lw_grid[j + 1] - lw_grid[j], 1e-12)
            c0 = _interp_1d(xf, self.per_call_sec[j], float(tok), extrapolate_high=True)
            c1 = _interp_1d(xf, self.per_call_sec[j + 1], float(tok), extrapolate_high=True)
            base = c0 * (1.0 - t_w) + c1 * t_w
        mult = self.choice_multiplier if kind == "S2" else 1.0
        return float(base * mult)


@dataclass(frozen=True)
class HardwareCostSurface:
    version: str
    tables: dict[str, TierCostTable]
    default_wave_size: int = 32

    @classmethod
    def load(cls, directory: str | Path = DEFAULT_SURFACE_DIR) -> HardwareCostSurface:
        root = Path(directory)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        surf_path = root / "surface.json"
        actual_sha = sha256(surf_path.read_bytes()).hexdigest()
        if manifest["artifacts"]["surface.json"] != actual_sha:
            raise ValueError(f"hardware cost surface checksum mismatch in {root}")
        payload = json.loads(surf_path.read_text(encoding="utf-8"))
        tables: dict[str, TierCostTable] = {}
        for tier, entry in payload["tiers"].items():
            tables[str(tier)] = TierCostTable(
                lengths=tuple(int(x) for x in entry["lengths"]),
                waves=tuple(int(x) for x in entry["waves"]),
                per_call_sec=tuple(
                    tuple(float(v) for v in row) for row in entry["per_call_sec"]
                ),
                choice_multiplier=float(entry.get("choice_multiplier", 1.0)),
                context_limit=int(payload.get("context_limit", 32768)),
            )
        return cls(
            version=str(manifest["version"]),
            tables=tables,
            default_wave_size=int(payload.get("default_wave_size", 32)),
        )

    def call_cost(
        self, tier: str, kind: str, tokens: int, wave_size: int | None = None
    ) -> float:
        w = self.default_wave_size if wave_size is None else int(wave_size)
        return self.tables[tier].estimate_call(kind, tokens, w)

    def as_catalog_curves(
        self, wave_size: int | None = None
    ) -> dict[tuple[str, str], Callable[[int], float]]:
        w = self.default_wave_size if wave_size is None else int(wave_size)
        curves: dict[tuple[str, str], Callable[[int], float]] = {}
        for tier, table in self.tables.items():
            for kind in ("S0", "S1", "S2", "S4"):
                cache: dict[int, float] = {}

                def _fn(tok: int, _tb=table, _k=kind, _w=w, _c=cache) -> float:
                    val = _c.get(tok)
                    if val is None:
                        val = _tb.estimate_call(_k, tok, _w)
                        _c[tok] = val
                    return val

                curves[tier, kind] = _fn
        return curves
