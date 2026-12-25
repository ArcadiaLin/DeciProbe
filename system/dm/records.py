"""Typed DM inputs, actions and receipts. Costs here are in card-seconds."""

from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["S0", "S1", "S2", "S4"]


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    prior: float | None = None
    features: tuple[tuple[str, float], ...] = ()
    text: str = ""
    entities: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionSpec:
    key: str
    kind: Kind
    tier: str
    members: tuple[str, ...]
    tokens: int
    cost: float
    group_key: str = ""
    k: int = 0
    bucket: str = ""
    entity_key: str = ""
    fingerprint: str = ""
    rate_source: str = "custom"


@dataclass(frozen=True)
class Observation:
    key: str
    probabilities: tuple[float, ...]
    invalid: bool = False
    overflow: bool = False
    card_seconds: float | None = None
    error: str = ""
    label_mass: float | None = None


@dataclass(frozen=True)
class ReplayBundle:
    candidates: tuple[Candidate, ...]
    actions: tuple[ActionSpec, ...]
    observations: tuple[Observation, ...] = field(repr=False)
    rates: tuple[tuple[str, float], ...] = ()
    # Platt coefficients on logits, by (kind, tier, bucket).
    calibration: tuple[tuple[str, str, str, float, float], ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()
    # Frozen 1D partition specs: (feature, zero_variant, bins, has_zero_bucket, edges).
    bucket_specs: tuple[tuple[str, bool, int, bool, tuple[float, ...]], ...] = ()
    # Optional online feature/view materialization costs in GPU card-seconds: (feature_name, card_s).
    feature_costs: tuple[tuple[str, float], ...] = ()
