"""Small JSON interface. Query semantics, policy parameters and guarantees stay separate."""

from dataclasses import asdict, is_dataclass
from fractions import Fraction
from math import inf, isfinite

from system.v2.contract import ACCOUNTS, Budgets, Pool, QueryContract, ReferenceProtocol

from .query import Controls, Guarantees, Job, Requirements


def wire(x):
    if is_dataclass(x):
        return wire(asdict(x))
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, float) and not isfinite(x):
        if x == inf:
            return "inf"
        raise ValueError("unexpected nonfinite report")
    if isinstance(x, dict):
        return {str(k): wire(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [wire(v) for v in x]
    if hasattr(x, "item"):
        return wire(x.item())
    return x


def _array(x):
    if not isinstance(x, (list, tuple)):
        raise TypeError("expected an array")
    return tuple(_array(v) if isinstance(v, (list, tuple)) else v for v in x)


def controls(doc, *, base=None):
    values = vars(base).copy() if base else {}
    values.update(doc)
    for k in ("widths", "tiers", "groups", "route_tiers", "reactions"):
        if k in values:
            values[k] = _array(values[k])
    return Controls(**values)


def split_total(total, *, part_share=0, tune_share=0, audit_share=0, unit="gpu_s"):
    """Floor a shared total once, allocate discrete shares and return the remainder to exec."""
    values = (total, part_share, tune_share, audit_share)
    if unit != "gpu_s" or any(
        type(x) not in (int, float) or not isfinite(x) or x < 0 for x in values
    ):
        raise ValueError("need a finite same-unit budget and nonnegative shares")
    raw, *shares = (Fraction(str(x)) for x in values)
    if sum(shares) > 1:
        raise ValueError("budget shares exceed total")
    ns = 10**9
    ticks = int(raw * ns)
    other = [int(ticks * s) for s in shares]

    def seconds(t):
        price = t // ns if t % ns == 0 else t / ns
        if Fraction(str(price)) * ns != t:
            raise ValueError("budget split exceeds the precision of a numeric seconds field")
        return price

    part, tune, audit = map(seconds, other)
    return Budgets(
        part=part,
        exec=seconds(ticks - sum(other)),
        tune=tune,
        audit=audit,
        pools=(Pool("total", ACCOUNTS, seconds(ticks)),),
        release_unused_tune=tune_share > 0,
    )


def parse_job(doc, *, op="filter"):
    data = dict(doc.get("query", {}))
    budgets = dict(data.pop("budgets", {}))
    if "total" in budgets:
        resource = split_total(**budgets)
    else:
        if "units" in budgets:
            budgets["units"] = _array(budgets["units"])
        if "pools" in budgets:
            pools = []
            for raw in budgets["pools"]:
                p = dict(raw)
                p["accounts"] = _array(p["accounts"])
                pools.append(Pool(**p))
            budgets["pools"] = tuple(pools)
        for k in ("part", "exec", "tune", "audit"):
            if budgets.get(k) == "inf":
                budgets[k] = inf
        resource = Budgets(**budgets)
    data.setdefault("op", op)
    ref = ReferenceProtocol(**data.pop("reference", {}))
    q = QueryContract(**data, budgets=resource, reference=ref)
    g = dict(doc.get("guarantees", {}))
    if "success" in g:
        g["success"] = _array(g["success"])
    return Job(
        Requirements(q, **doc.get("contract", {})),
        controls(doc.get("controls", {})),
        Guarantees(**g),
    )
