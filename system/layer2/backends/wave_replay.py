"""Wave-size-aware replay backend priced by the calibrated A800 HardwareCostSurface.

Unlike static `ReplayBackend` (which settles every action at a fixed nominal `W=32` cost),
`WaveSurfaceReplayBackend` groups each dispatched wave by model tier (matching `LocalDM.execute`'s
serialized per-tier execution), prices every action at the actual dispatched tier-batch size
`w_actual = len(batch)` using the frozen `HardwareCostSurface`, and optionally injects
deterministic empirical residual jitter or systematic positive latency drift to stress-test
tail-wave budget protection before dual-GPU live verification.
"""

from __future__ import annotations

import random
from dataclasses import replace
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from ...contracts import Observation, ReplayBundle

DEFAULT_BATCHES_CSV = Path("runs/main1/length-cost/batches.csv")


class CostSurfaceProtocol(Protocol):
    """Minimal duck-typed cost-surface interface to keep Layer 2 decoupled."""

    def call_cost(
        self, tier: str, kind: str, token_length: int, wave_size: int = 32
    ) -> float: ...


def load_empirical_residual_multipliers(
    surface: CostSurfaceProtocol,
    batches_csv: str | Path = DEFAULT_BATCHES_CSV,
    *,
    min_mult: float = 0.50,
    max_mult: float = 2.50,
) -> dict[str, tuple[float, ...]]:
    """Compute empirical `(actual_sec / hw_pred_sec)` batch multipliers from Main 1 real batches.

    Returns a mapping containing each observed tier key plus `"__all__"` for fallback.
    Uses pure timing metadata (`tier`, `kind`, `n`, `mean_length`, `seconds`) with zero labels.
    """
    path = Path(batches_csv)
    if not path.exists():
        raise FileNotFoundError(f"Empirical batch log not found: {path}")
    df = pd.read_csv(path)
    by_tier: dict[str, list[float]] = {}
    all_mults: list[float] = []
    for r in df.itertuples(index=False):
        tier = str(r.tier)
        kind = str(r.kind)
        n_calls = max(1, int(r.n))
        mean_len = max(1, int(round(float(r.mean_length))))
        actual = float(r.seconds)
        if not isfinite(actual) or actual <= 0.0:
            continue
        pred = float(n_calls) * surface.call_cost(
            tier, kind, mean_len, wave_size=min(64, n_calls)
        )
        if pred <= 1e-12:
            continue
        ratio = max(min_mult, min(max_mult, actual / pred))
        by_tier.setdefault(tier, []).append(ratio)
        all_mults.append(ratio)
    if not all_mults:
        raise ValueError(f"No valid batch residual ratios extracted from {path}")
    out = {t: tuple(vals) for t, vals in by_tier.items()}
    out["__all__"] = tuple(all_mults)
    return out


class WaveSurfaceReplayBackend:
    """Measured-predictive CPU replay backend settling each wave at actual tier-batch size."""

    budget_mode = "measured_predictive"

    def __init__(
        self,
        bundle: ReplayBundle,
        surface: CostSurfaceProtocol,
        *,
        residual_multipliers: dict[str, tuple[float, ...]] | tuple[float, ...] | None = None,
        drift_factor: float = 1.0,
        seed: int = 0,
        noise_label: str = "det_surface",
    ):
        self._specs = {a.key: a for a in bundle.actions}
        self.__records = {o.key: o for o in bundle.observations}
        if (
            len(self._specs) != len(bundle.actions)
            or len(self.__records) != len(bundle.observations)
            or self._specs.keys() != self.__records.keys()
        ):
            raise ValueError("missing or duplicate replay records")
        if not isfinite(drift_factor) or drift_factor <= 0.0:
            raise ValueError("drift_factor must be positive and finite")
        self.surface = surface
        self.drift_factor = float(drift_factor)
        self.seed = int(seed)
        self.noise_label = str(noise_label)
        if isinstance(residual_multipliers, dict):
            self._res_map: dict[str, tuple[float, ...]] | None = {
                str(k): tuple(float(v) for v in vs) for k, vs in residual_multipliers.items()
            }
        elif residual_multipliers:
            self._res_map = {"__all__": tuple(float(v) for v in residual_multipliers)}
        else:
            self._res_map = None
        self._used: set[str] = set()
        self.segments: list[tuple[str, tuple[str, ...], int, float]] = []
        self._wave_seq: int = 0

    def _draw_multiplier(self, tier: str, wave_seq: int) -> float:
        if not self._res_map:
            return 1.0
        pool = self._res_map.get(tier) or self._res_map.get("__all__")
        if not pool:
            return 1.0
        h = sha256(f"{self.seed}:{wave_seq}:{tier}".encode()).digest()
        idx = int.from_bytes(h[:8], "big") % len(pool)
        return float(pool[idx])

    def execute(self, actions) -> tuple[Observation, ...]:
        keys = [a.key for a in actions]
        if len(set(keys)) != len(keys) or any(
            self._specs.get(a.key) != a or a.key in self._used for a in actions
        ):
            raise PermissionError("unknown, altered or already dispatched action")
        self._used.update(keys)
        wave_seq = self._wave_seq
        self._wave_seq += 1

        batches: dict[str, list[Any]] = {}
        results: dict[str, Observation] = {}
        for a in actions:
            rec = self.__records[a.key]
            singleton = a.kind in ("S1", "S2") and len(a.members) == 1
            if singleton or rec.overflow or a.tokens <= 0:
                results[a.key] = replace(rec, card_seconds=0.0)
            else:
                batches.setdefault(a.tier, []).append(a)

        for tier, batch in batches.items():
            w_actual = len(batch)
            noise_mult = self._draw_multiplier(tier, wave_seq) * self.drift_factor
            base_costs = [
                self.surface.call_cost(a.tier, a.kind, a.tokens, wave_size=w_actual)
                for a in batch
            ]
            scaled = [max(0.0, float(c) * noise_mult) for c in base_costs]
            elapsed = fsum(scaled)
            total_tokens = sum(int(a.tokens) for a in batch)
            self.segments.append((tier, tuple(a.key for a in batch), total_tokens, elapsed))
            for a, c_s in zip(batch, scaled, strict=True):
                results[a.key] = replace(self.__records[a.key], card_seconds=c_s)

        return tuple(results[a.key] for a in actions)

    def provenance(self) -> tuple[tuple[str, str], ...]:
        return (
            ("backend", "WaveSurfaceReplayBackend"),
            ("surface_version", self.surface.version),
            ("noise_label", self.noise_label),
            ("drift_factor", f"{self.drift_factor:.4f}"),
            ("noise_seed", str(self.seed)),
            ("clock", "surface_per_tier_wave_size"),
        )
