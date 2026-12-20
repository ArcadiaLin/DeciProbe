"""Run configuration of System V2: mechanisms (ablation switches) and estimator parameters.

Every default is a documented prototype hyper-parameter (see system/v2/README.md §假设).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace

from .batching import BatchParams
from .valuation import ValuationParams

DEFAULT_SCHEMES = (
    "single",
    "bm25__zero_bucket_then_quantile__k4",
    "keyword_overlap__zero_bucket_then_quantile__k4",
)
DEFAULT_GROUPS = (("S1", 4), ("S1", 8), ("S2", 4), ("S2", 8))


@dataclass(frozen=True)
class Mechanisms:
    """Independent ablation switches. Turning all optional mechanisms off with a fixed tier,
    fixed batch and the single bucket reproduces the static pointwise baseline."""

    partition: bool = True
    schemes: tuple[str, ...] = DEFAULT_SCHEMES
    paid_view: str | None = None  # e.g. "bge_m3_cos__quantile__k4" (extension, pays B_part)
    adaptive_init_tier: bool = True
    init_tier: str | None = None
    tiers: tuple[str, ...] | None = None  # allowed optimizer tiers (default: catalog tiers)
    groups: tuple[tuple[str, int], ...] = DEFAULT_GROUPS
    upgrades: bool = True
    cascade_plans: bool = True
    mu: bool = True  # quota substitute value μ in valuation (admission always honors K)
    rewave: bool = True  # per-wave re-estimation; False freezes the first execution plan
    direction: bool = True
    calibration: bool = True  # local MAP from eligible paid pairs and optional extra anchors
    reuse_exec_pairs: bool = True
    probe_alpha: float = 0.05  # cumulative extra-probe cap as a share of B_exec; 0 disables
    struct_exit: bool = True
    exploration: bool = True
    fractional_dispatch: bool = False
    cross_plan_retry: bool = False
    local_replan: bool = False
    refill: bool = False


@dataclass(frozen=True)
class Params:
    seed: int = 20261211
    kappa: float = 8.0
    kappa_local: float = 16.0
    m0_cap: int = 64
    m0_floor: int = 16
    m0_frac: float = 0.02
    reference_w: int = 32
    reservation: str = "lock_min"  # lock_min | cover_max | cover_all (§4.2)
    max_upgrade_units: int = 5000
    probe_min_pairs: int = 3
    probes_per_wave: int = 2
    exit_min_groups: int = 3
    exit_ratio: float = 1.0
    optimistic_z: float = 1.645
    direction_z: float = 1.2816
    single_proxy: str = "bm25"
    anchor_batch: int = 4
    reuse_min_pairs: int = 4
    max_waves: int = 100000
    scan_lookahead: int = 64
    group_window: int = 32  # frozen groups inspected per (bucket, structure) and wave
    coverage_levels: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    pbar_prior_weight: float = 0.0  # 0 = spec (p̄ is the uniform-sample mean); >0 shrinks p̄ to the catalog prior
    valuation: ValuationParams = field(default_factory=ValuationParams)
    batch: BatchParams = field(default_factory=BatchParams)
    tail_guard: bool = True
    tail_z: float = 1.0


def _coerce(cls, data):
    if data is None:
        return cls()
    if isinstance(data, cls):
        return data
    kw = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        v = data[f.name]
        if f.name == "valuation":
            v = _coerce(ValuationParams, v)
        elif f.name == "batch":
            v = _coerce(BatchParams, v)
        elif f.name == "groups" and v is not None:
            v = tuple((str(a), int(b)) for a, b in v)
        elif isinstance(v, list):
            v = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        kw[f.name] = v
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**kw)


def mechanisms_from(d) -> Mechanisms:
    return _coerce(Mechanisms, d)


def params_from(d) -> Params:
    return _coerce(Params, d)


def to_dict(obj):
    if is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple | list):
        return [to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_dict(v) for k, v in obj.items()}
    return obj


def static_pointwise(tier: str, *, w: int = 32) -> tuple[Mechanisms, Params]:
    """Mechanism set that reduces the optimizer to the fixed pointwise baseline."""
    m = Mechanisms(
        partition=False,
        schemes=("single",),
        adaptive_init_tier=False,
        init_tier=tier,
        tiers=(tier,),
        groups=(),
        upgrades=False,
        cascade_plans=False,
        mu=False,
        rewave=True,
        direction=False,
        calibration=False,
        probe_alpha=0.0,
        struct_exit=False,
    )
    p = Params(batch=BatchParams(adaptive=False, fixed=w), tail_guard=False)
    return m, p


__all__ = ["Mechanisms", "Params", "mechanisms_from", "params_from", "replace", "static_pointwise", "to_dict"]
