"""Per-call cost model (系统描述 §2.1).

ĉ_{t,o}(L, w) interpolates the offline hardware table per call; a wave is split into the
sub-batches D that the backend actually co-batches (default: by tier) and priced as
Σ_D Σ_{a∈D} ĉ_{t_a,o_a}(L_a, |D|). Requests beyond the context window are not dispatchable.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..contracts import ActionSpec


def tier_batch_key(a: ActionSpec) -> str:
    return a.tier


@dataclass
class CostModel:
    """Predict per-call costs. ``surface`` follows HardwareCostSurface.call_cost.

    mode="surface": ĉ from the surface at the batch size; mode="static": ActionSpec.cost
    (wave-size independent replay settlement).
    """

    surface: object | None = None
    mode: str = "surface"
    context_limit: int = 32768
    batch_key: Callable[[ActionSpec], str] = tier_batch_key
    reference_w: int = 32

    def __post_init__(self):
        if self.mode not in ("surface", "static"):
            raise ValueError("cost mode must be surface|static")
        if self.mode == "surface" and self.surface is None:
            raise ValueError("surface mode needs a cost surface")
        self._cache: dict[tuple[str, str, int, int], float] = {}

    @property
    def version(self) -> str:
        return getattr(self.surface, "version", "static") if self.mode == "surface" else "static"

    def dispatchable(self, a: ActionSpec) -> bool:
        return 0 < a.tokens < self.context_limit

    def call(self, a: ActionSpec, w: int | None = None) -> float:
        """ĉ_{t,o}(L, w) for one request. Single-member group calls are free (never sent)."""
        if a.kind in ("S1", "S2") and len(a.members) == 1:
            return 0.0
        if not self.dispatchable(a):
            return 0.0
        if self.mode == "static":
            return float(a.cost)
        w = self.reference_w if w is None else max(1, int(w))
        key = (a.tier, a.kind, a.tokens, w)
        v = self._cache.get(key)
        if v is None:
            v = float(self.surface.call_cost(a.tier, a.kind, a.tokens, wave_size=w))
            self._cache[key] = v
        return v

    def tokens_cost(self, tier: str, kind: str, tokens: int, w: int | None = None) -> float:
        if self.mode == "static":
            raise ValueError("token pricing needs a surface")
        w = self.reference_w if w is None else max(1, int(w))
        if tokens <= 0 or tokens >= self.context_limit:
            return 0.0
        return float(self.surface.call_cost(tier, kind, tokens, wave_size=w))

    def wave(self, actions: Iterable[ActionSpec]) -> dict[str, float]:
        """Per-action predicted cost when the wave is co-batched by ``batch_key``."""
        acts = list(actions)
        sizes: dict[str, int] = defaultdict(int)
        for a in acts:
            if self.call(a, 1) > 0 or self.mode == "static":
                sizes[self.batch_key(a)] += 1
        return {a.key: self.call(a, sizes.get(self.batch_key(a), 1)) for a in acts}

    def wave_total(self, actions: Iterable[ActionSpec]) -> float:
        return float(sum(self.wave(actions).values()))

    def affine(self, tier: str, kind: str, w: int | None = None, L1: int = 512, L2: int = 4096) -> tuple[float, float]:
        """Fit c(L) = c0 + c1 L through two surface points (used for σ diagnostics)."""
        if self.mode == "static":
            return 0.0, 0.0
        a = self.tokens_cost(tier, kind, L1, w)
        b = self.tokens_cost(tier, kind, L2, w)
        c1 = (b - a) / (L2 - L1)
        return a - c1 * L1, c1
