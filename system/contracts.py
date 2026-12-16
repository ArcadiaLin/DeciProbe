"""Data shared between layers. Money units throughout replay are estimated GPU card-seconds."""

from dataclasses import dataclass, field
from math import inf, isfinite
from typing import Literal

Kind = Literal["S0", "S1", "S2", "S4"]
ReservationMode = Literal["lock_min_followup", "cover_max_branch", "best_effort"]
VerificationOrder = Literal[
    "insertion", "cheapest_first", "gain_per_cost", "posterior_gain_per_cost"
]


def group_required_paid_features(bucket: str, paid_features: set[str]) -> tuple[str, ...]:
    """Identify paid features whose full materialization is required before seeing a frozen group."""
    if not bucket or not paid_features:
        return ()
    parts = bucket.split("::")
    scheme = parts[1] if len(parts) >= 2 else bucket
    return tuple(sorted(f for f in paid_features if scheme == f or scheme.startswith(f"{f}__")))


@dataclass(frozen=True)
class QueryContract:
    budget: float = inf
    limit: int | None = None
    utility_floor: float | None = None
    epsilon: float | None = None
    reference: str = "9B"
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    allow_prior: bool = False
    wave_size: int = 32

    def __post_init__(self):
        if not self.budget >= 0 or self.wave_size < 1 or not isinstance(self.wave_size, int):
            raise ValueError("invalid budget or wave size")
        if self.limit is not None and (not isinstance(self.limit, int) or self.limit < 0):
            raise ValueError("invalid LIMIT")
        r, f, n = self.weights
        if not all(map(isfinite, self.weights)) or r <= 0 or min(f, n) < 0:
            raise ValueError("invalid utility weights")
        if self.utility_floor is not None and not isfinite(self.utility_floor):
            raise ValueError("invalid utility floor")
        if self.epsilon is not None and (
            not self.reference
            or self.utility_floor is not None
            or not isfinite(self.epsilon)
            or self.epsilon < 0
        ):
            raise ValueError("choose exactly one floor and a valid reference")

    @property
    def has_floor(self):
        return self.epsilon is not None or self.utility_floor is not None

    @property
    def mode(self):
        if not self.has_floor:
            return "budget"
        return "dual" if isfinite(self.budget) else "utility"

    def gain(self, p: float) -> float:
        r, f, n = self.weights
        return (r + n) * p - f * (1 - p)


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


@dataclass(frozen=True)
class Plan:
    """Estimates of final utility and paired difference, incremental cost."""

    name: str
    cost: float
    utility: float | None = None
    paired_delta: float | None = None
    step_gain: float | None = None
    step_cost: float | None = None


@dataclass(frozen=True)
class UnfulfilledCommitment:
    action_key: str
    candidate_id: str
    committed: float
    required: float
    available: float
    reason: str


@dataclass(frozen=True)
class Proposal:
    actions: tuple[ActionSpec, ...] = ()
    reason: str = ""
    estimate: Plan | None = None


@dataclass(frozen=True)
class Decision:
    candidate_id: str
    probability: float | None
    source: str
    dependencies: tuple[str, ...]
    eligible: bool = True
    triggered_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Balance:
    settled: float
    inflight: float
    committed: float
    new: float


@dataclass(frozen=True)
class WaveTrace:
    wave: int
    reason: str
    proposed: tuple[str, ...]
    dispatched: tuple[ActionSpec, ...]
    observations: tuple[Observation, ...]
    updates: tuple[Decision, ...]
    returned: tuple[str, ...]
    reserved: Balance
    settled: Balance
    rejected: tuple[tuple[str, str], ...] = ()
    estimate: Plan | None = None
    pending: tuple[str, ...] = ()
    alternatives: tuple[Plan, ...] = ()
    pilot_ratio: float | None = None
    thresholds: tuple[float, ...] | None = None
    unfulfilled: tuple[UnfulfilledCommitment, ...] = ()
    purpose: str = ""
    control_log: tuple[tuple[str, str], ...] = ()
    auxiliary_charges: tuple[tuple[str, float], ...] = ()
    feature_reveals: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class RunOutcome:
    contract: QueryContract
    returned: tuple[str, ...]
    decisions: tuple[Decision, ...]
    traces: tuple[WaveTrace, ...]
    cost: float
    stop_reason: str
    predicted_feasible: bool | None
    provenance: tuple[tuple[str, str], ...]
    pending: tuple[str, ...] = ()
    budget_mode: str = "replay_estimate"
    components: tuple[tuple[str, str], ...] = ()
    unfulfilled: tuple[UnfulfilledCommitment, ...] = ()
    unverified_reasons: tuple[tuple[str, str], ...] = ()
